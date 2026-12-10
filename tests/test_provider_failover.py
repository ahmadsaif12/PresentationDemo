"""Multiple LLM providers: chain resolution, automatic switching on
provider errors, and per-prompt token-usage accounting.

Providers are tried in order (primary resolved settings, then
config-stored providers, then numbered env providers). On 401/402/429/
5xx/timeout the same chat request retries on the next provider with
that provider's own model names. Every successful call's usage is
accumulated and returned with the chat result.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import app
from settings import CompanyConfig, OpenAIProvider, OpenAISettings


def _clean_env(monkeypatch):
    for key in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_MODEL", "OPENAI_STRONG_MODEL"):
        monkeypatch.delenv(key, raising=False)
    for i in range(2, 7):
        for suffix in ("API_KEY", "BASE_URL", "MODEL", "STRONG_MODEL"):
            monkeypatch.delenv(f"OPENAI_{suffix}_{i}", raising=False)


def _resp(content="ok", usage=None):
    msg = SimpleNamespace(
        content=content, tool_calls=None,
        model_dump=lambda: {"role": "assistant", "content": content},
    )
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=usage)


def _usage(prompt, completion):
    return SimpleNamespace(
        prompt_tokens=prompt, completion_tokens=completion,
        total_tokens=prompt + completion,
    )


def _err(status, text="boom"):
    exc = Exception(f"Error code: {status} - {text}")
    exc.status_code = status
    return exc


# ------------------------------------------------------------- chain resolution

def test_resolve_providers_chain_order_and_dedupe(monkeypatch):
    _clean_env(monkeypatch)
    cfg = CompanyConfig(id="prov_chain", name="P")
    cfg.openai.api_key = "k-primary"
    cfg.openai.base_url = "https://api.openai.com/v1"
    cfg.openai.providers = [
        OpenAIProvider(name="Backup", base_url="https://backup.example/v1",
                       model="m-backup", api_key="k-backup"),
        # duplicate of primary (same base+model+key) must be dropped
        OpenAIProvider(name="Dup", base_url="https://api.openai.com/v1",
                       model="gpt-4o-mini", api_key="k-primary"),
    ]
    monkeypatch.setenv("OPENAI_API_KEY_3", "k-env3")
    monkeypatch.setenv("OPENAI_BASE_URL_3", "https://env3.example/v1")
    monkeypatch.setenv("OPENAI_MODEL_3", "m-env3")

    chain = app.resolve_openai_providers(cfg)
    assert [p.base_url for p in chain] == [
        "https://api.openai.com/v1",
        "https://backup.example/v1",
        "https://env3.example/v1",
    ]
    assert chain[1].model == "m-backup"
    assert app._provider_label(chain[1], 1) == "Backup"


def test_resolve_providers_auto_switch_off(monkeypatch):
    _clean_env(monkeypatch)
    cfg = CompanyConfig(id="prov_off", name="P")
    cfg.openai.providers = [
        OpenAIProvider(name="Backup", base_url="https://backup.example/v1",
                       model="m2", api_key="k2"),
    ]
    cfg.openai.auto_switch = False
    assert len(app.resolve_openai_providers(cfg)) == 1


def test_parse_openai_providers_formats_and_key_preservation():
    existing = [OpenAIProvider(name="Old", base_url="https://old.example/v1",
                               model="m-old", api_key="keep-me")]
    text = (
        "# comment line\n"
        "\n"
        "OpenRouter | https://openrouter.ai/api/v1 | openai/gpt-4o-mini | sk-or-secret\n"
        "Second | https://second.example/v1 | m-second\n"
        "https://old.example/v1 | m-new\n"
        "https://bare.example/v1\n"
    )
    parsed = app._parse_openai_providers(text, existing)
    assert [p.base_url for p in parsed] == [
        "https://openrouter.ai/api/v1",
        "https://second.example/v1",
        "https://old.example/v1",
        "https://bare.example/v1",
    ]
    assert parsed[0].name == "OpenRouter" and parsed[0].api_key == "sk-or-secret"
    assert parsed[1].name == "Second" and parsed[1].api_key == ""
    # blank key keeps the previously saved key for the same base URL
    assert parsed[2].api_key == "keep-me" and parsed[2].name == "Old"
    assert parsed[3].model == "gpt-4o-mini"


# ------------------------------------------------------------- failover client

@pytest.mark.asyncio
async def test_failover_switches_on_429_and_records_usage(monkeypatch):
    _clean_env(monkeypatch)
    made = []

    def fake_client(api_key=None, base_url=None, **kw):
        client = MagicMock()
        if base_url == "https://one.example/v1":
            client.chat.completions.create = AsyncMock(side_effect=_err(429, "rate limit"))
        else:
            client.chat.completions.create = AsyncMock(
                return_value=_resp("from backup", _usage(10, 5)))
        made.append(client)
        return client

    monkeypatch.setattr(app, "AsyncOpenAI", fake_client)
    providers = [
        OpenAISettings(api_key="k1", base_url="https://one.example/v1",
                       model="m1", strong_model="s1", name="One"),
        OpenAISettings(api_key="k2", base_url="https://two.example/v1",
                       model="m2", strong_model="s2", name="Two"),
    ]
    ctx = app._fresh_usage()
    token = app._USAGE_CTX.set(ctx)
    try:
        client = app._FailoverClient(providers)
        resp = await client.chat.completions.create(
            model="s1", messages=[{"role": "user", "content": "hi"}])
        # sticky: second call stays on the working provider, model mapped
        resp2 = await client.chat.completions.create(
            model="m1", messages=[{"role": "user", "content": "again"}])
    finally:
        app._USAGE_CTX.reset(token)

    assert resp.choices[0].message.content == "from backup"
    calls = made[1].chat.completions.create.await_args_list
    assert calls[0].kwargs["model"] == "s2"  # strong model mapped to provider's strong
    assert calls[1].kwargs["model"] == "m2"
    assert ctx["total_tokens"] == 30 and ctx["calls"] == 2  # both calls served by provider Two
    assert ctx["provider"] == "Two"


@pytest.mark.asyncio
async def test_no_failover_on_bad_request(monkeypatch):
    _clean_env(monkeypatch)
    bad = MagicMock()
    bad.chat.completions.create = AsyncMock(side_effect=_err(400, "bad request"))
    good = MagicMock()
    good.chat.completions.create = AsyncMock(return_value=_resp("never"))
    clients = iter([bad, good])
    monkeypatch.setattr(app, "AsyncOpenAI", lambda **kw: next(clients))
    providers = [
        OpenAISettings(api_key="k1", base_url="https://one.example/v1", model="m1"),
        OpenAISettings(api_key="k2", base_url="https://two.example/v1", model="m2"),
    ]
    client = app._FailoverClient(providers)
    with pytest.raises(Exception) as excinfo:
        await client.chat.completions.create(model="m1", messages=[])
    assert "400" in str(excinfo.value)
    good.chat.completions.create.assert_not_awaited()


# ------------------------------------------------------------- usage in result

@pytest.mark.asyncio
async def test_run_chat_completion_attaches_token_usage(monkeypatch):
    _clean_env(monkeypatch)
    cfg = CompanyConfig(id="usage_test", name="U")
    tools = MagicMock()
    monkeypatch.setattr(app, "data_tools", {cfg.id: tools})
    client = MagicMock()
    client.chat.completions.create = AsyncMock(
        return_value=_resp("Hello ji", _usage(7, 3)))
    monkeypatch.setattr(app, "AsyncOpenAI", MagicMock(return_value=client))

    result = await app.run_chat_completion(
        cfg, [{"role": "user", "content": "tell me a joke"}], "s1")
    assert result["answer"] == "Hello ji"
    usage = result["usage"]
    assert usage["prompt_tokens"] == 7
    assert usage["completion_tokens"] == 3
    assert usage["total_tokens"] == 10
    assert usage["calls"] == 1
    assert usage["provider"]  # primary label always recorded on a live call


@pytest.mark.asyncio
async def test_cached_answer_reports_zero_usage(monkeypatch):
    _clean_env(monkeypatch)
    cfg = CompanyConfig(id="usage_cache", name="U")
    tools = MagicMock()
    monkeypatch.setattr(app, "data_tools", {cfg.id: tools})
    client = MagicMock()
    client.chat.completions.create = AsyncMock(
        return_value=_resp("Hello ji", _usage(7, 3)))
    monkeypatch.setattr(app, "AsyncOpenAI", MagicMock(return_value=client))
    msgs = [{"role": "user", "content": "tell me a joke"}]
    await app.run_chat_completion(cfg, list(msgs), "s1")
    r2 = await app.run_chat_completion(cfg, list(msgs), "s1")
    assert r2["usage"]["total_tokens"] == 0
    assert r2["usage"]["cached"] is True
    assert client.chat.completions.create.await_count == 1
