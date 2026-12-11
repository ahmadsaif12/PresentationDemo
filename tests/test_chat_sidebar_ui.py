"""Chat sidebar UI (dashboard nav, model picker, user card, quota) + the
model-selection backend behind the header picker.

Backend: picker entries come only from configured providers; a selection
reorders the failover chain (picked provider first, picked model) and is
part of the answer-cache key. Frontend: index.html wires the sidebar nav
(Dashboard/Chat/Companies/API Settings/Refresh/Admin), Recent history,
the bottom-left username + Free/Upgrade card, the model picker, and the
daily-quota chip/banner/admin modal to those endpoints.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import app
from settings import CompanyConfig, OpenAIProvider, OpenAISettings

INDEX_HTML = Path(__file__).resolve().parent.parent / "index.html"
PAGE = INDEX_HTML.read_text(encoding="utf-8")


def _clean_env(monkeypatch):
    for key in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_MODEL", "OPENAI_STRONG_MODEL"):
        monkeypatch.delenv(key, raising=False)
    for i in range(2, 7):
        for suffix in ("API_KEY", "BASE_URL", "MODEL", "STRONG_MODEL"):
            monkeypatch.delenv(f"OPENAI_{suffix}_{i}", raising=False)


def _final(content):
    msg = SimpleNamespace(
        tool_calls=None, content=content,
        model_dump=lambda: {"role": "assistant", "content": content},
    )
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def _two_provider_providers():
    return [
        OpenAISettings(api_key="k1", base_url="https://one.example/v1",
                       model="m1", strong_model="s1", name="One"),
        OpenAISettings(api_key="k2", base_url="https://two.example/v1",
                       model="m2", strong_model="s2", name="Two"),
    ]


def test_model_entries_list_configured_models_only():
    entries = app._model_entries(_two_provider_providers())
    assert [(e["id"], e["provider"], e["is_default"], e["is_strong"]) for e in entries] == [
        ("0|m1", "One", True, False),
        ("0|s1", "One", False, True),
        ("1|m2", "Two", False, False),
        ("1|s2", "Two", False, True),
    ]


def test_apply_model_selection_reorders_and_validates():
    chain = _two_provider_providers()

    picked = app._apply_model_selection(chain, "1|s2")
    assert picked[0].base_url == "https://two.example/v1" and picked[0].model == "s2"
    assert picked[1].base_url == "https://one.example/v1"  # rest keep failover order

    plain = app._apply_model_selection(chain, "s1")  # plain model name also works
    assert plain[0].model == "s1" and plain[0].base_url == "https://one.example/v1"

    # Unknown/arbitrary selections can never inject a model: chain unchanged.
    for bad in ("", "evil-model", "9|nope", "0|not-configured"):
        out = app._apply_model_selection(chain, bad)
        assert [p.base_url for p in out] == [p.base_url for p in chain]
        assert out[0].model == "m1"


@pytest.mark.asyncio
async def test_chat_uses_selected_provider_model(monkeypatch):
    _clean_env(monkeypatch)
    cfg = CompanyConfig(id="model_pick", name="M")
    cfg.openai.api_key = "k1"
    cfg.openai.base_url = "https://one.example/v1"
    cfg.openai.model = "m1"
    cfg.openai.strong_model = "s1"
    cfg.openai.providers = [
        OpenAIProvider(name="Two", base_url="https://two.example/v1",
                       model="m2", strong_model="s2", api_key="k2"),
    ]
    monkeypatch.setattr(app, "data_tools", {cfg.id: MagicMock()})
    seen = []

    def fake_client(api_key=None, base_url=None, **kw):
        client = MagicMock()
        async def create(**kwargs):
            seen.append((base_url, kwargs.get("model")))
            return _final("picked answer")
        client.chat.completions.create = AsyncMock(side_effect=create)
        return client

    monkeypatch.setattr(app, "AsyncOpenAI", fake_client)
    app._chat_cache_clear()
    result = await app.run_chat_completion(
        cfg, [{"role": "user", "content": "tell me a joke"}], "s", model="1|s2")
    assert result["answer"] == "picked answer"
    assert seen and seen[0] == ("https://two.example/v1", "s2")
    assert result["usage"]["model"] == "s2"
    assert result["usage"]["provider"] == "Two"


@pytest.mark.asyncio
async def test_answer_cache_separates_models(monkeypatch):
    _clean_env(monkeypatch)
    cfg = CompanyConfig(id="model_cache", name="M")
    monkeypatch.setattr(app, "data_tools", {cfg.id: MagicMock()})
    client = MagicMock()
    client.chat.completions.create = AsyncMock(
        side_effect=[_final("mini answer"), _final("strong answer")])
    monkeypatch.setattr(app, "AsyncOpenAI", MagicMock(return_value=client))
    app._chat_cache_clear()
    msgs = [{"role": "user", "content": "tell me a joke"}]

    r1 = await app.run_chat_completion(cfg, list(msgs), "s")  # default model
    r2 = await app.run_chat_completion(cfg, list(msgs), "s", model="gpt-4o")  # strong
    r3 = await app.run_chat_completion(cfg, list(msgs), "s", model="gpt-4o")  # cached
    assert r1["answer"] == "mini answer"
    assert r2["answer"] == "strong answer"
    assert r3["answer"] == "strong answer"
    assert client.chat.completions.create.await_count == 2


def test_http_me_and_models_endpoints(monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setattr(app, "LOCAL_LOGIN_USERNAME", "admin")
    monkeypatch.setattr(app, "LOCAL_LOGIN_PASSWORD", "pw-test")
    app._quota_reset()
    client = TestClient(app.app)

    assert client.get("/api/me").status_code == 401  # unauthenticated

    login = client.post("/api/login", json={"UserName": "admin", "UserPws": "pw-test"})
    assert login.status_code == 200 and login.json()["username"] == "admin"

    me = client.get("/api/me")
    assert me.status_code == 200
    body = me.json()
    assert body["username"] == "admin" and body["plan"] == "Free" and body["is_admin"] is True
    assert body["quota"]["username"] == "admin"

    models = client.get("/api/chat/models")
    assert models.status_code == 200
    data = models.json()
    assert data["models"] and data["default_model"] in {m["id"] for m in data["models"]}
    assert all("|" in m["id"] and m["model"] and m["provider"] for m in data["models"])


# --------------------------------------------------------------- frontend

def test_sidebar_dashboard_navigation_wired():
    for marker in (
        'id="sidebarNav"', 'onclick="openDashboard()"', "Dashboard", 'onclick="openChatPanel()"',
        'onclick="refreshData()"', "Refresh data",
        'id="sidebarAdminNav"', "Admin approvals", "openAdminModal()",
        "function syncSidebarNav", "function openDashboard", "function openChatPanel",
        "function openSettingsPanel",
    ):
        assert marker in PAGE, marker

    # Company switching stays on the header company badge; the sidebar has
    # Dashboard/Chat plus ONE Settings item opening the settings screen
    # (Refresh data / Clear cache / Admin approvals live there as Actions).
    nav = PAGE.split('id="sidebarNav"', 1)[1].split("</nav>", 1)[0]
    assert "Companies" not in nav and "Refresh data" not in nav and "Admin approvals" not in nav
    assert 'data-nav="companies"' not in PAGE and 'data-nav="settings"' in PAGE
    user_menu = PAGE.split('id="userMenu"', 1)[1].split("</div>", 1)[0]
    assert "API Settings" not in user_menu and "Switch company" not in user_menu
    assert 'id="chatCompanyBadge"' in PAGE and "showConfigSwitcher()" in PAGE


def test_sidebar_recent_history_and_user_card():
    for marker in (
        'id="chatHistory"', "renderSidebar()", "Previous 7 days", "Previous 30 days",
        'id="sidebarUsername"', 'id="sidebarPlan"', 'id="sidebarAvatar"', "Free plan",
        'id="upgradePill"', ">Upgrade<", 'id="userMenu"', "toggleUserMenu(event)",
        "renderUserCard", "/api/me", "openUpgradeModal", 'id="modalUpgrade"',
    ):
        assert marker in PAGE, marker


def test_header_model_picker_wired_to_backend():
    for marker in (
        'id="modelBtn"', 'id="modelBtnLabel"', 'id="modelMenu"', 'id="modelMenuList"',
        "toggleModelMenu(event)", "loadModels", "/api/chat/models", "selectModel",
        "model: state.selectedModel", "localStorage.setItem('chat_model'",
    ):
        assert marker in PAGE, marker


def test_chat_design_polish_markers():
    """Claude/ChatGPT-style look: centered column, borderless assistant
    messages, rounded composer card, sparkle/initial avatars."""
    for marker in (
        "ChatGPT/Claude-style polish",
        ".message.assistant .content { background: transparent; border: none; }",
        ".chat-input-wrapper:focus-within",
        "border-radius: 26px",
        "max-width: 768px",
        "<h3>How can I help?</h3>",
        "'✦'",
        "currentUsername().trim()[0]",
        # Best-UI pass: distinct sidebar tone, wide dashboard, decluttered
        # header on smaller screens, reduced-motion support.
        "--sidebar-bg",
        ".welcome-container { width: 100%; max-width: none; height: 100%;",
        ".screen-welcome { justify-content: flex-start; overflow: hidden; padding: 0; }",
        "prefers-reduced-motion",
        ".chat-header-right .btn span { display: none; }",
        ".empty-state svg { width: 72px;",
        # Chat-scoped warm-neutral palette + polished login card.
        ".screen-chat {",
        "--bg-primary: #212121;",
        "--sidebar-bg: #171717;",
        '[data-theme="light"] .screen-chat {',
        "--bg-primary: #ffffff;",
        "#screenLogin .settings-container { max-width: 400px; max-height: calc(100vh - 48px); border-radius: 16px; overflow: hidden; }",
        "#screenLogin .btn-group .btn { flex: 1; }",
    ):
        assert marker in PAGE, marker
    assert "🤖" not in PAGE and "'👤'" not in PAGE
    # Login stays simple: no glow background / stacked pill buttons.
    assert "radial-gradient" not in PAGE
    assert "flex-direction: column-reverse" not in PAGE
    # One matching sidebar row system (no per-row tints/fills) + modal palette.
    for marker in (
        ".chat-sidebar { background: var(--bg-primary); }",
        ".chat-new-btn { justify-content: flex-start;",
        ".chat-new-btn { color: #ffffff; }",
        ".upgrade-pill { background: transparent;",
        "#sidebarAdminNav { background: transparent;",
        ".chat-history-group-label { font-size: 12px; text-transform: none;",
        ".modal-overlay {",
        "--bg-card: #2b2b2d;",
    ):
        assert marker in PAGE, marker
    assert ">Recent</div>" not in PAGE  # group labels (Today/...) are the headings now


def test_navbar_only_theme_toggle_and_composer_bar():
    """Navbar (header) carries ONLY the theme toggle. Model picker and the
    provider badge (“Auto · <provider>”) live in the chat composer bar;
    the company badge moved to the sidebar brand row."""
    header = PAGE.split('<header class="chat-header">', 1)[1].split("</header>", 1)[0]
    assert "toggleTheme()" in header and "themeIconSun" in header and "themeIconMoon" in header
    for gone in ("modelBtn", "chatCompanyBadge", "providerBadge", "asOfDate",
                 "New Chat", "Logout", "refreshData()"):
        assert gone not in header, gone
    for marker in (
        "composer-bar", "composer-left", "composer-actions",
        'id="providerBadge"', ">Auto</span>", "Auto · ${usage.provider}",
        'id="sidebarReopen"', "sidebar-reopen", "sidebar-brand",
        "Previous 30 days", "'Older'",
    ):
        assert marker in PAGE, marker
    # ChatGPT-style history rows: plain titles, no per-row leading icon.
    assert "${CHAT_ICON}" not in PAGE and "const CHAT_ICON" not in PAGE
    # No As-of/date control anywhere in chat (date is sent automatically).
    assert 'id="asOfDate"' not in PAGE and "composer-asof" not in PAGE
    assert "updateAsOfDate" not in PAGE
    assert "as_of_date: state.asOfDate ||" in PAGE


def test_browser_refresh_restores_same_screen():
    """Refresh must reopen the screen/conversation the user was on (chat
    refreshes only the chat), not restart from the settings screen.

    Regression: UI state saved only chatId (no screen) and restore
    required a saved chatId, so a fresh chat or the dashboard bounced
    back to settings on F5."""
    for marker in (
        "screen: state.currentScreen",
        "savedUi.screen",
        "target === 'settings'",
        "target === 'welcome'",
        "target === 'chat'",
        "openChat(savedUi.chatId)",
        "loadChatSuggestions(); renderSidebar();",
        "await loadWelcomeData();",
    ):
        assert marker in PAGE, marker
    show_screen_body = PAGE.split("function showScreen(", 1)[1].split("function ", 1)[0]
    assert "saveUiState()" in show_screen_body


def test_daily_quota_ui_wired():
    for marker in (
        'id="quotaChip"', 'id="quotaBanner"', 'id="quotaBannerText"',
        "Request permission from administration", "requestQuotaPermission",
        "/api/quota/request", "/api/quota/status", 'id="modalQuota"',
        'id="modalAdmin"', "loadAdminRequests", 'data-admin-action="approve"',
        "data-admin-action=\"reject\"", "setGlobalLimit", "setUserLimit",
        "/api/quota/limit", "applyQuota", "quota_exhausted",
    ):
        assert marker in PAGE, marker
