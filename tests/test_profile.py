"""Unit tests for the TrustedRouter Hermes provider plugin (no Hermes install needed)."""

import pytest


@pytest.fixture
def profile(load_plugin):
    return load_plugin[0]


@pytest.fixture
def plugin(load_plugin):
    return load_plugin[1]


@pytest.fixture
def seeded(load_plugin):
    """Plugin with a catalog seeded for the default endpoint (no network)."""
    prof, module = load_plugin
    module._seed(
        module._endpoint(None),
        [
            {"id": "trustedrouter/auto", "supported_parameters": ["max_tokens"]},
            {
                "id": "openai/gpt-5.4",
                "supported_parameters": ["tools", "reasoning", "reasoning_effort"],
                "architecture": {"input_modalities": ["text", "image"]},
                "pricing": {"prompt": "0.000002"},
            },
            {
                "id": "cheap/vision-mini",
                "supported_parameters": ["tools"],
                "architecture": {"input_modalities": ["text", "image"]},
                "pricing": {"prompt": "0.0000001"},
            },
            {
                "id": "plain/text-only",
                "supported_parameters": ["tools", "temperature"],
                "architecture": {"input_modalities": ["text"]},
                "pricing": {"prompt": "0.00000005"},
            },
            {"id": "undeclared/model", "supported_parameters": []},
        ],
    )
    return prof, module


def test_registers_one_profile(profile):
    assert profile.name == "trustedrouter"


def test_endpoint_and_auth(profile):
    assert profile.base_url == "https://api.trustedrouter.com/v1"
    assert profile.env_vars == ("TRUSTEDROUTER_API_KEY", "TRUSTEDROUTER_BASE_URL")
    assert profile.signup_url == "https://trustedrouter.com/"


def test_aliases_present(profile):
    for alias in ("tr", "trusted-router", "quill-router"):
        assert alias in profile.aliases


def test_offline_fallbacks_are_routing_aliases(profile):
    assert profile.fallback_models[0] == "trustedrouter/auto"
    assert all(m.startswith("trustedrouter/") for m in profile.fallback_models)


def test_declares_vision(profile):
    assert profile.supports_vision is True


def test_reasoning_extras_passthrough(profile):
    # supports_reasoning=False → no reasoning payload
    assert profile.build_api_kwargs_extras(supports_reasoning=False) == ({}, {})
    # explicit config is passed through as an OpenRouter/OpenAI-compatible block
    extra_body, top = profile.build_api_kwargs_extras(
        supports_reasoning=True, reasoning_config={"effort": "high"}
    )
    assert extra_body == {"reasoning": {"effort": "high"}}
    assert top == {}
    # default when enabled with no config
    extra_body, _ = profile.build_api_kwargs_extras(supports_reasoning=True)
    assert extra_body == {"reasoning": {"enabled": True, "effort": "medium"}}


def test_fetch_models_accepts_base_url_kwarg(profile):
    """Hermes passes base_url unconditionally; the override must accept it."""
    assert profile.fetch_models(api_key=None, base_url=None, timeout=1.0) is None


def test_fetch_models_swallows_errors(profile, load_plugin):
    """A catalog fetch failure returns None rather than raising into discovery."""
    base = type(profile).__mro__[1]  # the stub ProviderProfile
    original = base.fetch_models

    def boom(self, *, api_key=None, base_url=None, timeout=8.0):
        raise RuntimeError("network down")

    base.fetch_models = boom
    try:
        assert profile.fetch_models(api_key=None) is None
    finally:
        base.fetch_models = original


def test_fetch_models_serves_seeded_catalog(seeded):
    prof, _ = seeded
    models = prof.fetch_models(api_key="k")
    assert models[0] == "trustedrouter/auto"
    assert "openai/gpt-5.4" in models


def test_catalog_is_keyed_by_endpoint(seeded):
    """A custom base_url must not be served the default endpoint's catalog."""
    prof, module = seeded
    assert module._cached("https://self-hosted.example/v1") is None
    assert module._cached(None) is not None


def test_reasoning_suppressed_for_declared_non_reasoning_model(seeded):
    prof, _ = seeded
    assert prof.supported_reasoning_efforts("plain/text-only") == ()
    assert prof.build_api_kwargs_extras(
        supports_reasoning=True, model="plain/text-only"
    ) == ({}, {})


def test_reasoning_kept_for_reasoning_model(seeded):
    prof, _ = seeded
    assert prof.supported_reasoning_efforts("openai/gpt-5.4") is None
    extra_body, _ = prof.build_api_kwargs_extras(
        supports_reasoning=True, model="openai/gpt-5.4"
    )
    assert extra_body == {"reasoning": {"enabled": True, "effort": "medium"}}


def test_routing_alias_never_yields_a_negative_verdict(seeded):
    """Alias rows describe the alias, not the model that serves the request."""
    prof, _ = seeded
    assert prof.supported_reasoning_efforts("trustedrouter/auto") is None
    extra_body, _ = prof.build_api_kwargs_extras(
        supports_reasoning=True, model="trustedrouter/auto"
    )
    assert extra_body == {"reasoning": {"enabled": True, "effort": "medium"}}


def test_undeclared_params_are_unknown_not_none(seeded):
    prof, _ = seeded
    assert prof.supported_reasoning_efforts("undeclared/model") is None


def test_unknown_model_and_cold_cache_are_unknown(profile):
    assert profile.supported_reasoning_efforts("never/heard-of-it") is None
    extra_body, _ = profile.build_api_kwargs_extras(
        supports_reasoning=True, model="never/heard-of-it"
    )
    assert extra_body == {"reasoning": {"enabled": True, "effort": "medium"}}


def test_aux_model_is_the_server_side_alias(profile):
    assert profile.resolve_aux_model() == "trustedrouter/cheap"


def test_vision_models_come_from_the_catalog(seeded):
    prof, _ = seeded
    # cheapest tool-calling model that accepts image input
    assert prof.default_vision_model() == "cheap/vision-mini"
    assert prof.resolve_aux_model(vision=True) == "cheap/vision-mini"


def test_vision_hooks_are_empty_while_cold(profile):
    assert profile.default_vision_model() is None
    assert profile.resolve_aux_model(vision=True) == ""
