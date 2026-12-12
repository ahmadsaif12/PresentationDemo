"""Front page (API Settings) UI polish contracts.

Visual-only update: gradient backdrop, rounded elevated card, icon-tile
header with subtitle, Step-1 progress bar, section cards, prominent
Save & Continue footer, and small-screen stacking. All element IDs,
handlers and flows must stay intact.
"""

from pathlib import Path

INDEX_HTML = Path(__file__).resolve().parent.parent / "index.html"


def _html():
    return INDEX_HTML.read_text(encoding="utf-8")


def test_settings_frontpage_polish_css_present():
    html = _html()
    assert ".settings-icon" in html
    assert ".settings-sub" in html
    assert ".settings-progress" in html
    assert "#screenSettings .btn-primary" in html
    assert "#screenSettings .btn-group" in html
    # Soft linear backdrop on the front page only; the Login screen keeps
    # its simple flat background (no radial glow anywhere in the page).
    assert "#screenSettings {" in html
    assert "linear-gradient(160deg" in html
    assert "radial-gradient" not in html


def test_settings_frontpage_markup_and_progress_present():
    html = _html()
    assert '<span class="settings-icon" aria-hidden="true">' in html
    assert "Connect your company data source to start chatting." in html
    assert '<div class="settings-progress" aria-hidden="true"><span style="width: 25%;"></span></div>' in html


def test_settings_frontpage_responsive_rules_present():
    html = _html()
    assert "@media (max-width: 640px)" in html
    assert "#screenSettings .btn-group { flex-direction: column; align-items: stretch; }" in html


def test_login_screen_polish_css_and_markup():
    html = _html()
    # Same icon-tile header + subtitle treatment as the front page, with
    # the Step-2 progress bar (50%).
    assert "Welcome back — sign in to continue." in html
    assert '<div class="settings-progress" aria-hidden="true"><span style="width: 50%;"></span></div>' in html
    # Softer elevated card + green focus ring/button (later rules layer
    # over the original simple-login rules, which stay verbatim below).
    assert '#screenLogin .settings-container { box-shadow: 0 24px 60px rgba(0, 0, 0, 0.35), var(--shadow-sm); }' in html
    assert '#screenLogin input[type="text"]:focus, #screenLogin input[type="password"]:focus { border-color: #22c55e;' in html
    assert "linear-gradient(135deg, #4ade80, #22c55e)" in html


def test_login_screen_simple_contract_preserved():
    html = _html()
    # Exact strings other design tests rely on must survive untouched.
    assert "#screenLogin .settings-container { max-width: 400px; max-height: calc(100vh - 48px); border-radius: 16px; overflow: hidden; }" in html
    assert "#screenLogin .btn-group .btn { flex: 1; }" in html
    assert "radial-gradient" not in html
    # Same login fields, handlers and side-by-side Back/Login buttons.
    assert 'id="screenLogin"' in html
    assert '<span class="badge">Step 2 of 4</span>' in html
    assert 'id="loginForm" novalidate onsubmit="handleLogin(event)"' in html
    assert 'id="loginUserName"' in html and 'id="loginUserPws"' in html
    assert "showScreen('settings'); return false;" in html
    assert 'id="loginResult"' in html


def test_settings_frontpage_functionality_unchanged():
    html = _html()
    # Same fields, handlers and primary actions as before the UI update.
    assert 'id="screenSettings"' in html
    assert 'id="screenIndicator">Step 1 of 4' in html
    assert 'id="domainName"' in html and "onDomainChange(this.value)" in html
    assert 'id="apiPreset"' in html and "applyApiPreset(this.value)" in html
    assert "addApiFromUi()" in html
    assert "refreshData()" in html and "clearCache(); return false;" in html
    assert "testConnection()" in html
    assert "Save &amp; Continue" in html or "Save & Continue" in html
    assert 'id="configSaveResult"' in html
