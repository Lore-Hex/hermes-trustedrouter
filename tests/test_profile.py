"""Unit tests for the TrustedRouter Hermes provider plugin (no Hermes install needed)."""

from __future__ import annotations

import json
import urllib.request
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
PLUGIN_DIR = ROOT / "plugins" / "model-providers" / "trustedrouter"


def _catalog_bytes(*models: dict[str, Any]) -> bytes:
    return json.dumps({"data": list(models)}).encode("utf-8")


def _seed(module: Any, *models: dict[str, Any], base_url: str | None = None) -> None:
    """Seed the in-memory catalog cache directly without hitting HTTP."""
    parsed_models, parsed_aliases = module._parse_catalog({"data": list(models)})
    key = module._catalog_key(base_url or module.DEFAULT_BASE_URL)
    module._catalogs[key] = module._Catalog(
        parsed_models,
        parsed_aliases,
        module.time.monotonic(),
        datetime.now(UTC),
    )


_AUTO_PRESET = {
    "id": "trustedrouter/auto",
    "context_length": 1_048_576,
    "pricing": {
        "prompt": "0.000000026375",
        "completion": "0.00000007385",
        "prompt_max": "0.000003165",
        "completion_max": "0.000015825",
    },
    "architecture": {
        "modality": "text+image->text",
        "input_modalities": ["text", "image"],
        "output_modalities": ["text"],
    },
    "supported_parameters": ["tools", "tool_choice", "max_tokens"],
    "reasoning": None,
    "trustedrouter": {
        "aliases": ["nyte/auto", "trustedrouter/auto-routing", "nyte/auto-routing"],
        "route_kind": "auto_pool",
        "supports_chat": True,
        "configuration_hidden": False,
        "internal_only": False,
        "synthetic_monitor": False,
        "capabilities": None,
    },
}

_E2E_PRESET = {
    "id": "trustedrouter/e2e",
    "context_length": 1_048_576,
    "pricing": {
        "prompt": "0.00000001055",
        "completion": "0.00000007385",
        "prompt_max": "0.000001477",
        "completion_max": "0.000007385",
    },
    "architecture": {
        "input_modalities": ["text", "image"],
        "output_modalities": ["text"],
    },
    "supported_parameters": ["tools", "max_tokens"],
    "trustedrouter": {
        "aliases": ["nyte/e2e"],
        "supports_chat": True,
        "privacy_tier": 4,
    },
}

_FREE_PRESET = {
    "id": "trustedrouter/free",
    "context_length": 128_000,
    "pricing": {"prompt": "0", "completion": "0"},
    "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
    "supported_parameters": ["max_tokens"],
    "trustedrouter": {"aliases": ["nyte/free"], "supports_chat": True},
}

_GPT5_MODEL = {
    "id": "openai/gpt-5",
    "context_length": 400_000,
    "pricing": {
        "prompt": "0.00000125",
        "completion": "0.00001",
        "input_cache_read": "0.000000125",
    },
    "architecture": {
        "input_modalities": ["text", "image"],
        "output_modalities": ["text"],
    },
    "supported_parameters": [
        "tools",
        "tool_choice",
        "max_tokens",
        "reasoning",
        "reasoning_effort",
    ],
    "reasoning": {
        "mandatory": True,
        "default_enabled": False,
        "supported_efforts": ["high", "medium", "low", "minimal"],
        "default_effort": "medium",
    },
    "trustedrouter": {
        "supports_chat": True,
        "capabilities": {
            "tools": True,
            "vision": True,
            "reasoning_effort": ["minimal", "low", "medium", "high"],
        },
    },
}

_OPTIONAL_REASONING_MODEL = {
    "id": "anthropic/claude-optional-think",
    "context_length": 200_000,
    "pricing": {
        "prompt": "0.000003",
        "completion": "0.000015",
        "input_cache_read": "0.0000003",
        "input_cache_write": "0.00000375",
    },
    "architecture": {
        "input_modalities": ["text", "image"],
        "output_modalities": ["text"],
    },
    "supported_parameters": ["tools", "reasoning", "reasoning_effort"],
    "reasoning": {
        "mandatory": False,
        "default_enabled": False,
        "supported_efforts": ["low", "medium", "high", "none"],
        "default_effort": "medium",
    },
    "trustedrouter": {"supports_chat": True},
}

_CHEAP_VISION_MODEL = {
    "id": "cheap/vision-mini",
    "context_length": 131_072,
    "pricing": {"prompt": "0.0000001", "completion": "0.0000004"},
    "architecture": {
        "input_modalities": ["text", "image"],
        "output_modalities": ["text"],
    },
    "supported_parameters": ["tools", "temperature"],
    "trustedrouter": {
        "supports_chat": True,
        "capabilities": {"tools": True, "vision": True, "reasoning_effort": None},
    },
}

_PLAIN_TEXT_MODEL = {
    "id": "plain/text-only",
    "context_length": 65_536,
    "pricing": {"prompt": "0.00000005", "completion": "0.0000001"},
    "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
    "supported_parameters": ["tools", "temperature"],
    "trustedrouter": {
        "supports_chat": True,
        "capabilities": {"tools": True, "vision": False, "reasoning_effort": None},
    },
}

_UNDECLARED_MODEL = {
    "id": "undeclared/model",
    "supported_parameters": [],
    "trustedrouter": {"supports_chat": True},
}


# ── Profile identity & manifest ──────────────────────────────────────────────


def test_registers_profile_on_import_and_via_entry_point(harness) -> None:
    profile = harness.profile
    module = harness.module

    assert profile.name == "trustedrouter"
    assert profile.base_url == "https://api.trustedrouter.com/v1"
    assert profile.models_url == "https://api.trustedrouter.com/v1/models"
    assert profile.auth_type == "api_key"
    assert profile.env_vars == ("TRUSTEDROUTER_API_KEY", "TRUSTEDROUTER_BASE_URL")
    assert profile.signup_url == "https://trustedrouter.com/"
    assert profile.supports_vision is True
    assert profile.default_aux_model == "trustedrouter/cheap"
    for alias in ("tr", "trusted-router", "trustedrouter.com", "api.trustedrouter.com", "quill-router", "nyte"):
        assert alias in profile.aliases

    module.register(object())
    assert harness.registered == [profile, profile]


def test_offline_fallbacks_cover_core_routing_presets(harness) -> None:
    fallbacks = harness.profile.fallback_models
    assert fallbacks[0] == "trustedrouter/auto"
    for required in (
        "trustedrouter/auto",
        "trustedrouter/zdr",
        "trustedrouter/e2e",
        "trustedrouter/confidential",
        "trustedrouter/fast",
        "trustedrouter/cheap",
        "trustedrouter/free",
    ):
        assert required in fallbacks
    assert all(m.startswith("trustedrouter/") for m in fallbacks)


def test_manifest_matches_module_metadata(harness) -> None:
    text = (PLUGIN_DIR / "plugin.yaml").read_text(encoding="utf-8")
    assert "name: trustedrouter\n" in text
    assert "kind: model-provider\n" in text
    assert f"version: {harness.module.__version__}\n" in text
    assert 'requires_hermes: ">=0.22.6"\n' in text
    assert "name: TRUSTEDROUTER_API_KEY\n" in text


# ── Live catalog parsing & filtering ─────────────────────────────────────────


def test_fetch_models_filters_hidden_internal_synthetic_and_non_chat(harness) -> None:
    harness.response = _catalog_bytes(
        _AUTO_PRESET,
        _E2E_PRESET,
        _GPT5_MODEL,
        {
            "id": "trustedrouter/internal-probe",
            "trustedrouter": {"internal_only": True, "supports_chat": True},
        },
        {
            "id": "trustedrouter/athena-1.0",
            "trustedrouter": {"configuration_hidden": True, "supports_chat": True},
        },
        {
            "id": "trustedrouter/canary-monitor",
            "trustedrouter": {"synthetic_monitor": True, "supports_chat": True},
        },
        {
            "id": "openai/text-embedding-3-large",
            "trustedrouter": {"supports_chat": False, "supports_embeddings": True},
        },
        {
            "id": "legacy/top-level-non-chat",
            "supports_chat": False,
        },
        {
            "id": "recraft/recraftv4",
            "architecture": {
                "input_modalities": ["text"],
                "output_modalities": ["image"],
            },
        },
        {
            "id": "audio/whisper-v3",
            "type": "audio",
        },
    )

    models = harness.profile.fetch_models()

    assert models == [
        "trustedrouter/auto",
        "trustedrouter/e2e",
        "openai/gpt-5",
        "nyte/auto",
        "trustedrouter/auto-routing",
        "nyte/auto-routing",
        "nyte/e2e",
    ]


def test_fetch_models_handles_600_plus_live_shape_catalog(harness) -> None:
    presets = [
        {
            "id": f"trustedrouter/{tier}",
            "context_length": 1_048_576,
            "pricing": {"prompt": "0.0000001", "completion": "0.0000002"},
            "supported_parameters": ["tools", "max_tokens"],
            "trustedrouter": {
                "aliases": [f"nyte/{tier}"],
                "supports_chat": True,
                "internal_only": False,
                "configuration_hidden": False,
                "synthetic_monitor": False,
            },
        }
        for tier in ("auto", "zdr", "e2e", "confidential", "fast", "cheap", "free")
    ]
    upstream = [
        {
            "id": f"vendor-{i % 12}/model-{i}",
            "context_length": 128_000 + (i % 4) * 64_000,
            "pricing": {
                "prompt": f"0.00000{1 + (i % 9)}",
                "completion": f"0.0000{1 + (i % 5)}",
            },
            "architecture": {
                "input_modalities": ["text", "image"] if i % 3 == 0 else ["text"],
                "output_modalities": ["text"],
            },
            "supported_parameters": ["tools", "max_tokens"]
            + (["reasoning", "reasoning_effort"] if i % 4 == 0 else []),
            "trustedrouter": {
                "supports_chat": True,
                "capabilities": {
                    "tools": True,
                    "vision": i % 3 == 0,
                },
            },
        }
        for i in range(600)
    ]
    hidden_rows = [
        {"id": f"hidden/row-{j}", "trustedrouter": {"configuration_hidden": True}}
        for j in range(15)
    ]
    harness.response = _catalog_bytes(*presets, *upstream, *hidden_rows)

    models = harness.profile.fetch_models()

    assert models is not None
    # 7 presets + 600 upstream models + 7 nyte/* aliases = 614 exposed routes
    assert len(models) == 614
    assert models[:7] == [
        "trustedrouter/auto",
        "trustedrouter/zdr",
        "trustedrouter/e2e",
        "trustedrouter/confidential",
        "trustedrouter/fast",
        "trustedrouter/cheap",
        "trustedrouter/free",
    ]
    assert "nyte/auto" in models
    assert "nyte/e2e" in models
    assert "nyte/confidential" in models
    assert all(not mid.startswith("hidden/") for mid in models)
    assert harness.profile.live_context_length("nyte/auto") == 1_048_576
    assert harness.profile.live_context_length("vendor-0/model-0") == 128_000


def test_catalog_populates_model_capabilities_including_aliases(harness) -> None:
    harness.response = _catalog_bytes(
        _AUTO_PRESET,
        _FREE_PRESET,
        _GPT5_MODEL,
        _PLAIN_TEXT_MODEL,
        {
            "id": "top-provider/ctx-fallback",
            "top_provider": {"context_length": 512_000},
            "architecture": {"input_modalities": ["text", "image"]},
            "trustedrouter": {"supports_chat": True},
        },
    )

    harness.profile.fetch_models()
    caps = harness.profile.model_capabilities

    assert caps["openai/gpt-5"] == {
        "supports_tools": True,
        "supports_vision": True,
        "supports_reasoning": True,
        "context_window": 400_000,
    }
    assert caps["plain/text-only"] == {
        "supports_tools": True,
        "supports_vision": False,
        "supports_reasoning": False,
        "context_window": 65_536,
    }
    assert caps["trustedrouter/auto"] == {
        "supports_tools": True,
        "supports_vision": True,
        "context_window": 1_048_576,
    }
    assert caps["nyte/auto"] == caps["trustedrouter/auto"]
    # Routing aliases never get negative tool/reasoning verdicts even when
    # supported_parameters lists only max_tokens.
    assert "supports_tools" not in caps["trustedrouter/free"]
    assert "supports_reasoning" not in caps["trustedrouter/free"]
    assert caps["trustedrouter/free"]["context_window"] == 128_000
    assert caps["top-provider/ctx-fallback"]["context_window"] == 512_000


# ── Context length & pricing / cost estimation ───────────────────────────────


def test_live_context_length_resolves_models_and_aliases(harness) -> None:
    harness.secrets["TRUSTEDROUTER_API_KEY"] = "scoped-key"
    harness.response = _catalog_bytes(_AUTO_PRESET, _GPT5_MODEL)

    assert harness.profile.live_context_length("openai/gpt-5", api_key="caller-key") == 400_000
    assert harness.profile.live_context_length("trustedrouter/auto") == 1_048_576
    assert harness.profile.live_context_length("nyte/auto") == 1_048_576
    assert harness.profile.live_context_length("unknown/model") is None
    # Single cached fetch; caller key won.
    assert [r.authorization for r in harness.requests] == ["Bearer caller-key"]


def test_usage_cost_calculated_from_per_token_rates(harness) -> None:
    _seed(harness.module, _GPT5_MODEL, _OPTIONAL_REASONING_MODEL, _FREE_PRESET, _AUTO_PRESET)

    usage = SimpleNamespace(
        input_tokens=1_000_000,
        output_tokens=500_000,
        cache_read_tokens=2_000_000,
        cache_write_tokens=0,
    )
    cost = harness.profile.get_usage_cost("openai/gpt-5", usage)

    assert isinstance(cost, harness.cost_result_cls)
    # 1M * $1.25/M + 0.5M * $10/M + 2M * $0.125/M = $1.25 + $5.00 + $0.25 = $6.50
    assert cost.amount_usd == Decimal("6.5")
    assert cost.status == "estimated"
    assert cost.source == "provider_models_api"
    assert cost.label == "~$6.50"
    assert cost.pricing_version == "trustedrouter-models-api"

    # Cache write supported when published
    write_usage = SimpleNamespace(
        input_tokens=1_000_000,
        output_tokens=100_000,
        cache_read_tokens=0,
        cache_write_tokens=200_000,
    )
    write_cost = harness.profile.get_usage_cost("anthropic/claude-optional-think", write_usage)
    # $3.00 + $1.50 + $0.75 = $5.25
    assert write_cost.amount_usd == Decimal("5.25")
    assert write_cost.label == "~$5.25"

    # Zero-cost route (and its nyte/* alias)
    free_usage = SimpleNamespace(
        input_tokens=10_000,
        output_tokens=5_000,
        cache_read_tokens=0,
        cache_write_tokens=0,
    )
    free_cost = harness.profile.get_usage_cost("nyte/free", free_usage)
    assert free_cost.amount_usd == Decimal("0")
    assert free_cost.label == "$0.00"


def test_usage_cost_returns_none_when_unknown_incomplete_or_range_priced(harness) -> None:
    usage = SimpleNamespace(
        input_tokens=100, output_tokens=50, cache_read_tokens=0, cache_write_tokens=10
    )
    # Cold cache
    assert harness.profile.get_usage_cost("openai/gpt-5", usage) is None

    _seed(harness.module, _GPT5_MODEL, _AUTO_PRESET)
    # Unknown model
    assert harness.profile.get_usage_cost("unknown/model", usage) is None
    # Missing cache_write rate when cache_write_tokens > 0 -> unpriced rather than undercounted
    assert harness.profile.get_usage_cost("openai/gpt-5", usage) is None
    # Range-priced pool route (prompt_max != prompt) -> unpriced rather than misleading floor
    simple_usage = SimpleNamespace(
        input_tokens=100, output_tokens=50, cache_read_tokens=0, cache_write_tokens=0
    )
    assert harness.profile.get_usage_cost("trustedrouter/auto", simple_usage) is None
    assert harness.requests == []


@pytest.mark.parametrize(
    ("amount", "label"),
    [
        ("0", "$0.00"),
        ("0.0046", "~$0.0046"),
        ("0.00001", "~$<0.0001"),
        ("1.234", "~$1.23"),
    ],
)
def test_cost_label_formatting(harness, amount: str, label: str) -> None:
    assert harness.module._cost_label(Decimal(amount)) == label


# ── build_extra_body & TRUSTEDROUTER_MIN_PRIVACY ─────────────────────────────


@pytest.mark.parametrize("tier", ["zdr", "e2e", "confidential", "trusted", "no_store", "e2ee"])
def test_extra_body_applies_min_privacy_from_secret_scope(
    harness, monkeypatch: pytest.MonkeyPatch, tier: str
) -> None:
    monkeypatch.setenv("TRUSTEDROUTER_MIN_PRIVACY", "zdr")
    harness.secrets["TRUSTEDROUTER_MIN_PRIVACY"] = f"  {tier.upper()}  "

    assert harness.profile.build_extra_body(session_id="sess-1") == {
        "provider": {"min_privacy": tier}
    }


def test_extra_body_ignores_bare_env_and_invalid_min_privacy(
    harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bare os.environ must not bypass secret_scope
    monkeypatch.setenv("TRUSTEDROUTER_MIN_PRIVACY", "e2e")
    assert harness.profile.build_extra_body() == {}

    # Invalid values are ignored safely
    harness.secrets["TRUSTEDROUTER_MIN_PRIVACY"] = "invalid-tier"
    assert harness.profile.build_extra_body() == {}


def test_extra_body_composes_with_provider_preferences(harness) -> None:
    harness.secrets["TRUSTEDROUTER_MIN_PRIVACY"] = "zdr"

    body = harness.profile.build_extra_body(provider_preferences={"sort": "throughput"})
    assert body == {"provider": {"sort": "throughput", "min_privacy": "zdr"}}

    # Explicit request preference wins over env default
    override = harness.profile.build_extra_body(
        provider_preferences={"min_privacy": "confidential", "allow_fallbacks": False}
    )
    assert override == {
        "provider": {"min_privacy": "confidential", "allow_fallbacks": False}
    }


# ── Reasoning controls & clamping ────────────────────────────────────────────


def test_reasoning_controls_when_cold_and_seeded(harness) -> None:
    profile = harness.profile

    # Disabled globally
    assert profile.build_api_kwargs_extras(supports_reasoning=False) == ({}, {})
    # Explicit passthrough while cold
    assert profile.build_api_kwargs_extras(
        supports_reasoning=True, reasoning_config={"effort": "high"}
    ) == ({"reasoning": {"effort": "high"}}, {})
    # Default medium while cold
    assert profile.build_api_kwargs_extras(supports_reasoning=True) == (
        {"reasoning": {"enabled": True, "effort": "medium"}},
        {},
    )
    assert harness.requests == []
    assert len(harness.pending) == 1


def test_reasoning_suppressed_clamped_and_mandatory_handled(harness) -> None:
    _seed(
        harness.module,
        _AUTO_PRESET,
        _GPT5_MODEL,
        _OPTIONAL_REASONING_MODEL,
        _PLAIN_TEXT_MODEL,
        _UNDECLARED_MODEL,
    )
    profile = harness.profile

    # Non-reasoning model -> suppressed
    assert profile.supported_reasoning_efforts("plain/text-only") == ()
    assert profile.build_api_kwargs_extras(
        supports_reasoning=True, model="plain/text-only"
    ) == ({}, {})

    # Reasoning model with supported_efforts=['minimal','low','medium','high'] -> clamped
    assert profile.supported_reasoning_efforts("openai/gpt-5") == (
        "minimal",
        "low",
        "medium",
        "high",
    )
    assert profile.build_api_kwargs_extras(
        supports_reasoning=True,
        model="openai/gpt-5",
        reasoning_config={"enabled": True, "effort": "xhigh"},
    ) == ({"reasoning": {"enabled": True, "effort": "high"}}, {})
    assert profile.build_api_kwargs_extras(
        supports_reasoning=True,
        model="openai/gpt-5",
        reasoning_config={"enabled": True, "effort": "ultra"},
    ) == ({"reasoning": {"enabled": True, "effort": "high"}}, {})

    # Mandatory reasoning model omits disable payload instead of causing 400
    assert profile.build_api_kwargs_extras(
        supports_reasoning=True,
        model="openai/gpt-5",
        reasoning_config={"enabled": False},
    ) == ({}, {})
    assert profile.build_api_kwargs_extras(
        supports_reasoning=True,
        model="openai/gpt-5",
        reasoning_config={"effort": "none"},
    ) == ({}, {})

    # Non-mandatory model accepts disable payload
    assert profile.build_api_kwargs_extras(
        supports_reasoning=True,
        model="anthropic/claude-optional-think",
        reasoning_config={"enabled": False},
    ) == ({"reasoning": {"enabled": False}}, {})

    # Routing aliases (trustedrouter/* and nyte/*) never get negative verdicts
    assert profile.supported_reasoning_efforts("trustedrouter/auto") is None
    assert profile.supported_reasoning_efforts("nyte/auto") is None
    assert profile.build_api_kwargs_extras(
        supports_reasoning=True, model="trustedrouter/auto"
    ) == ({"reasoning": {"enabled": True, "effort": "medium"}}, {})
    assert profile.build_api_kwargs_extras(
        supports_reasoning=True, model="nyte/auto"
    ) == ({"reasoning": {"enabled": True, "effort": "medium"}}, {})

    # Undeclared/unknown stay unknown
    assert profile.supported_reasoning_efforts("undeclared/model") is None
    assert profile.supported_reasoning_efforts("never/heard-of-it") is None


# ── Security: URL validation, redirects, size caps, secret scope ─────────────


@pytest.mark.parametrize(
    "base_url",
    [
        "https://api.trustedrouter.com/v1",
        "https://api.confidential.trustedrouter.com/v1",
        "http://localhost:8080/v1",
        "http://sub.localhost:8080/v1",
        "http://127.0.0.1:8080/v1",
        "http://[::1]:8080/v1",
    ],
)
def test_catalog_fetch_allows_https_and_loopback(harness, base_url: str) -> None:
    harness.response = _catalog_bytes(_GPT5_MODEL)

    assert harness.profile.fetch_models(api_key="secret", base_url=base_url) == [
        "openai/gpt-5"
    ]
    assert harness.requests[0].url == f"{base_url}/models"
    assert harness.requests[0].authorization == "Bearer secret"


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://proxy.example.com/v1",
        "http://api.trustedrouter.com/v1",
        "http://127.evil.com/v1",
        "file:///etc/passwd",
        "ftp://api.trustedrouter.com/v1",
        "https:///missing-host",
    ],
)
def test_catalog_fetch_refuses_non_https_non_loopback_urls(harness, bad_url: str) -> None:
    harness.response = _catalog_bytes(_GPT5_MODEL)

    assert harness.profile.fetch_models(api_key="secret", base_url=bad_url) is None
    assert harness.requests == []


def test_catalog_fetch_never_follows_redirects(harness) -> None:
    module = harness.module
    request = urllib.request.Request(
        "https://api.trustedrouter.com/v1/models",
        headers={"Authorization": "Bearer secret"},
    )
    assert any(
        isinstance(handler, module._NoRedirect)
        for handler in harness.real_opener.handlers
    )
    assert (
        module._NoRedirect().redirect_request(
            request, None, 302, "Found", {}, "https://elsewhere.example/models"
        )
        is None
    )


def test_catalog_fetch_rejects_oversized_response(
    harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness.response = _catalog_bytes(_GPT5_MODEL)
    monkeypatch.setattr(harness.module, "_MAX_CATALOG_BYTES", len(harness.response) - 1)

    assert harness.profile.fetch_models(api_key="secret") is None


def test_secret_reading_uses_hermes_secret_scope_and_handles_unscoped(
    harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TRUSTEDROUTER_API_KEY", "process-env-key")
    harness.secrets["TRUSTEDROUTER_API_KEY"] = "scoped-key"
    harness.response = _catalog_bytes(_GPT5_MODEL)

    assert harness.profile.fetch_models() == ["openai/gpt-5"]
    assert harness.requests[0].authorization == "Bearer scoped-key"

    # UnscopedSecretError falls back gracefully to unauthenticated public fetch
    harness.profile.invalidate_catalog_cache()
    harness.unscoped_secret = True
    assert harness.profile.fetch_models() == ["openai/gpt-5"]
    assert harness.requests[1].authorization is None


def test_base_url_env_override_comes_from_secret_scope(harness) -> None:
    harness.secrets["TRUSTEDROUTER_BASE_URL"] = "https://api.confidential.trustedrouter.com/v1/"
    harness.response = _catalog_bytes(_E2E_PRESET)

    models = harness.profile.fetch_models()
    assert models == ["trustedrouter/e2e", "nyte/e2e"]
    assert harness.requests[0].url == "https://api.confidential.trustedrouter.com/v1/models"


# ── Caching, retry backoff, background refresh & invalidation ────────────────


def test_failed_fetch_backs_off_and_recovers_after_retry_window(harness, clock) -> None:
    harness.response = OSError("network unreachable")

    for _ in range(5):
        assert harness.profile.live_context_length("openai/gpt-5", api_key="secret") is None
    assert len(harness.requests) == 1

    clock.advance(harness.module._CATALOG_RETRY_SECONDS)
    harness.response = _catalog_bytes(_GPT5_MODEL)
    assert harness.profile.live_context_length("openai/gpt-5", api_key="secret") == 400_000
    assert len(harness.requests) == 2


def test_failure_without_key_does_not_block_retry_with_key(harness) -> None:
    harness.response = OSError("401 Unauthorized")
    assert harness.profile.fetch_models() is None

    harness.response = _catalog_bytes(_GPT5_MODEL)
    assert harness.profile.fetch_models(api_key="secret") == ["openai/gpt-5"]
    assert [r.authorization for r in harness.requests] == [None, "Bearer secret"]


def test_last_good_catalog_served_when_refresh_fails(harness, clock) -> None:
    harness.response = _catalog_bytes(_GPT5_MODEL)
    assert harness.profile.live_context_length("openai/gpt-5") == 400_000

    clock.advance(harness.module._CATALOG_TTL_SECONDS)
    harness.response = OSError("upstream timeout")
    assert harness.profile.live_context_length("openai/gpt-5") == 400_000
    assert len(harness.requests) == 2


def test_hot_path_refreshes_in_background_without_blocking(harness) -> None:
    harness.response = _catalog_bytes(_GPT5_MODEL)

    # Cold: returns immediately and queues one refresh thread
    assert harness.profile.supported_reasoning_efforts("openai/gpt-5") is None
    assert harness.requests == []
    assert len(harness.pending) == 1

    # Duplicate hot-path call does not queue a second thread
    harness.profile.supported_reasoning_efforts("openai/gpt-5")
    assert len(harness.pending) == 1

    harness.run_background()
    assert harness.profile.supported_reasoning_efforts("openai/gpt-5") == (
        "minimal",
        "low",
        "medium",
        "high",
    )
    assert len(harness.requests) == 1
    assert harness.pending == []


def test_invalidate_catalog_cache_forces_refetch(harness) -> None:
    harness.response = _catalog_bytes(_GPT5_MODEL)

    harness.profile.fetch_models()
    harness.profile.invalidate_catalog_cache()
    harness.profile.fetch_models()

    assert len(harness.requests) == 2


def test_catalog_is_keyed_by_endpoint(harness) -> None:
    _seed(harness.module, _GPT5_MODEL)
    harness.response = _catalog_bytes(_PLAIN_TEXT_MODEL)

    assert harness.profile.fetch_models(base_url="https://self-hosted.example/v1") == [
        "plain/text-only"
    ]
    assert harness.profile.fetch_models() == ["openai/gpt-5"]


# ── Auxiliary & vision model selection ───────────────────────────────────────


def test_aux_and_vision_model_selection(harness) -> None:
    assert harness.profile.resolve_aux_model() == "trustedrouter/cheap"
    assert harness.profile.default_vision_model() is None
    assert harness.profile.resolve_aux_model(vision=True) == ""

    _seed(harness.module, _AUTO_PRESET, _GPT5_MODEL, _CHEAP_VISION_MODEL, _PLAIN_TEXT_MODEL)
    assert harness.profile.default_vision_model() == "cheap/vision-mini"
    assert harness.profile.resolve_aux_model(vision=True) == "cheap/vision-mini"
