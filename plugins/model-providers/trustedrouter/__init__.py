"""TrustedRouter.com provider profile.

TrustedRouter is a router: one endpoint in front of many upstream models, so
what the wire accepts varies per model rather than per provider. Its
``GET /v1/models`` catalog declares that per model (OpenRouter-shaped:
``supported_parameters`` plus ``architecture.input_modalities``), so the
capability hooks below answer from that catalog instead of from constants that
rot as the roster moves.

The catalog is fetched once per endpoint and cached in memory; every hook that
runs on a request path reads the cache only and returns "unknown" while cold.
"""

import logging
import threading
from typing import Any

from providers import register_provider
from providers.base import ProviderProfile

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.trustedrouter.com/v1"

#: Routing aliases resolve to a different upstream model per request, so their
#: catalog rows describe the alias, not the model that will serve the call —
#: ``trustedrouter/auto`` lists only ``max_tokens`` yet reaches models that take
#: tools and reasoning. Never read a *negative* capability verdict off one.
_ALIAS_PREFIX = "trustedrouter/"

#: endpoint URL -> {model id: catalog entry}
_catalog: dict[str, dict[str, dict]] = {}
_lock = threading.Lock()


def _endpoint(base_url: str | None) -> str:
    return (base_url or DEFAULT_BASE_URL).strip().rstrip("/")


def _fetch_catalog(*, api_key: str | None, base_url: str | None, timeout: float) -> list | None:
    """Return the raw ``/v1/models`` ``data`` array, or None on any failure.

    Routed through Hermes' credentialed-URL opener so the catalog probe keeps
    the same redirect/SSRF handling as the rest of the core. When that helper
    is unavailable (plugin imported outside a Hermes install) we do not
    hand-roll a credentialed request — the caller falls back to the base
    implementation, which yields ids without capability metadata.
    """
    import json
    import urllib.request

    try:
        from hermes_cli.urllib_security import open_credentialed_url
    except Exception:
        return None

    req = urllib.request.Request(_endpoint(base_url) + "/models")
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    req.add_header("Accept", "application/json")
    try:
        from providers.base import _profile_user_agent

        req.add_header("User-Agent", _profile_user_agent())
    except Exception:
        pass
    try:
        with open_credentialed_url(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode())
    except Exception as exc:
        logger.debug("trustedrouter: catalog fetch failed: %s", exc)
        return None
    items = payload if isinstance(payload, list) else payload.get("data", [])
    return items if isinstance(items, list) else None


def _seed(endpoint: str, items: list) -> dict[str, dict]:
    entries = {
        str(i["id"]): i
        for i in items
        if isinstance(i, dict) and i.get("id")
    }
    with _lock:
        _catalog[endpoint] = entries
    return entries


def _cached(base_url: str | None = None) -> dict[str, dict] | None:
    """Cached catalog for *base_url*. Never performs I/O — safe on the hot path."""
    with _lock:
        return _catalog.get(_endpoint(base_url))


def _params(entry: dict) -> list[str]:
    value = entry.get("supported_parameters")
    return [str(p) for p in value] if isinstance(value, list) else []


def _accepts_images(entry: dict) -> bool:
    architecture = entry.get("architecture")
    modalities = architecture.get("input_modalities") if isinstance(architecture, dict) else None
    return "image" in modalities if isinstance(modalities, list) else False


def _prompt_price(entry: dict) -> float:
    pricing = entry.get("pricing")
    try:
        return float((pricing or {}).get("prompt"))
    except (TypeError, ValueError):
        return float("inf")


def _cheapest(entries: dict[str, dict], *, vision: bool) -> str | None:
    """Cheapest tool-calling model in the catalog, optionally image-capable."""
    candidates = [
        (mid, entry)
        for mid, entry in entries.items()
        if not mid.startswith(_ALIAS_PREFIX)
        and "tools" in _params(entry)
        and (not vision or _accepts_images(entry))
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda item: (_prompt_price(item[1]), item[0]))[0]


def _declares_no_reasoning(model: str | None, base_url: str | None = None) -> bool:
    """True only when the catalog positively says *model* takes no reasoning fields.

    False for routing aliases, for unknown ids, and while the cache is cold —
    every case where the honest answer is "don't know", which leaves the
    caller's default in place.
    """
    mid = str(model or "").strip()
    if not mid or mid.startswith(_ALIAS_PREFIX):
        return False
    entries = _cached(base_url)
    entry = entries.get(mid) if entries else None
    if not isinstance(entry, dict):
        return False
    params = _params(entry)
    # An empty list is a row that declares nothing, not a row that declares "none".
    return bool(params) and not {"reasoning", "reasoning_effort"} & set(params)


class TrustedRouterProfile(ProviderProfile):
    """TrustedRouter.com — end-to-end encrypted OpenRouter-compatible routing."""

    def fetch_models(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 8.0,
    ) -> list[str] | None:
        """Live catalog, cached per endpoint; the same payload seeds the capability cache.

        Order is preserved: TrustedRouter lists the routing aliases first and
        the picker shows them that way.
        """
        endpoint = _endpoint(base_url)
        cached = _cached(base_url)
        if cached is not None:
            return list(cached) or None
        items = _fetch_catalog(api_key=api_key, base_url=base_url, timeout=timeout)
        if items is not None:
            return list(_seed(endpoint, items)) or None
        try:
            return super().fetch_models(api_key=api_key, base_url=base_url, timeout=timeout)
        except Exception as exc:
            logger.debug("fetch_models(trustedrouter): %s", exc)
            return None

    def supported_reasoning_efforts(self, model: str | None) -> tuple[str, ...] | None:
        """``()`` for models the catalog says take no reasoning fields, else unknown.

        TrustedRouter publishes *whether* a model accepts ``reasoning`` /
        ``reasoning_effort``, not which effort levels it accepts, so there is no
        vocabulary to clamp onto — the tri-state is used for its other two arms.
        """
        return () if _declares_no_reasoning(model) else None

    def build_api_kwargs_extras(
        self,
        *,
        reasoning_config: dict | None = None,
        supports_reasoning: bool = False,
        model: str | None = None,
        base_url: str | None = None,
        **context: Any,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """TrustedRouter accepts OpenRouter/OpenAI-compatible reasoning payloads.

        Suppressed for models the catalog declares as taking none: a router
        forwards the field to an upstream that may reject it outright.
        """
        if not supports_reasoning or _declares_no_reasoning(model, base_url):
            return {}, {}
        if reasoning_config is not None:
            return {"reasoning": dict(reasoning_config)}, {}
        return {"reasoning": {"enabled": True, "effort": "medium"}}, {}

    def resolve_aux_model(self, *, vision: bool = False) -> str:
        """Cheap tier for auxiliary work, resolved by the router rather than pinned.

        ``trustedrouter/cheap`` is a server-side alias, so it tracks the catalog
        with no client release. It carries no image guarantee, so the vision
        variant falls back to the cheapest image-capable model on record.
        """
        if not vision:
            return "trustedrouter/cheap"
        entries = _cached()
        return (_cheapest(entries, vision=True) or "") if entries else ""

    def default_vision_model(self) -> str | None:
        """Cheapest image-capable model in the live catalog; None while cold."""
        entries = _cached()
        return _cheapest(entries, vision=True) if entries else None


trustedrouter = TrustedRouterProfile(
    name="trustedrouter",
    aliases=(
        "tr",
        "trusted-router",
        "trustedrouter.com",
        "quillrouter",
        "quill-router",
    ),
    env_vars=("TRUSTEDROUTER_API_KEY", "TRUSTEDROUTER_BASE_URL"),
    display_name="TrustedRouter.com",
    description="TrustedRouter.com - end-to-end encrypted OpenRouter-compatible LLM router",
    signup_url="https://trustedrouter.com/",
    base_url=DEFAULT_BASE_URL,
    supports_vision=True,
    # Routing aliases, not model ids: they never retire, so an offline picker
    # built from them still reaches a live model.
    fallback_models=(
        "trustedrouter/auto",
        "trustedrouter/fast",
        "trustedrouter/cheap",
        "trustedrouter/zdr",
        "trustedrouter/e2e",
    ),
)

register_provider(trustedrouter)
