"""TrustedRouter model provider profile for Hermes Agent.

TrustedRouter (https://trustedrouter.com) is an OpenAI/OpenRouter-compatible
LLM router running inside Google Confidential Space hardware-attested TEEs,
exposing 500+ upstream models and server-resolved routing presets at
``https://api.trustedrouter.com/v1``.

Hermes integration
------------------
The plugin extends Hermes only through documented ``ProviderProfile`` hooks
and never patches Hermes modules, which the Hermes plugin catalog requires:

* ``build_extra_body`` applies optional ``TRUSTEDROUTER_MIN_PRIVACY`` floors
  (e.g. ``zdr``, ``e2e``, ``confidential``) and forwards provider preferences.
* ``build_api_kwargs_extras`` and ``supported_reasoning_efforts`` pass and
  clamp reasoning controls per model from the live catalog.
* ``fetch_models`` lists all public chat models and ``trustedrouter/*`` /
  ``nyte/*`` routing presets from ``GET /v1/models``.
* ``live_context_length`` reports each model's context window from the live
  catalog.
* ``get_usage_cost`` estimates turn costs from TrustedRouter's per-token rates.
* ``model_capabilities`` carries per-model tool, vision, reasoning and context
  metadata.
* ``resolve_aux_model`` and ``default_vision_model`` select cheap/vision routes
  dynamically without hardcoded model IDs that rot.
* ``invalidate_catalog_cache`` supports ``/model --refresh``.

Model metadata comes from TrustedRouter's live ``GET /v1/models`` catalog,
cached in memory per base URL. Hooks called on the request path read only the
cache: when it is cold or stale they start a single background refresh and
return immediately so a slow or failing catalog never delays a request.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import threading
import time
import urllib.request
from collections.abc import Mapping
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from typing import Any, NamedTuple
from urllib.parse import urlparse

__version__ = "1.0.0"

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.trustedrouter.com/v1"

_CATALOG_TTL_SECONDS = 300.0
# After a failed fetch, wait this long before asking TrustedRouter again.
_CATALOG_RETRY_SECONDS = 60.0
_CATALOG_TIMEOUT_SECONDS = 8.0
# The live catalog (~600 models) is ~1.5 MB; cap well above growth while
# bounding malformed or hostile responses.
_MAX_CATALOG_BYTES = 16 * 1024 * 1024

_SUBCENT = Decimal("0.01")

#: Routing presets resolve to a different upstream model per request, so their
#: catalog rows describe the preset rather than the exact serving model. Never
#: derive a *negative* capability verdict (no tools / no reasoning) from one.
_ALIAS_PREFIXES = ("trustedrouter/", "nyte/")

_REASONING_EFFORT_ORDER = (
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
)

_VALID_MIN_PRIVACY = frozenset(
    {"no_store", "zdr", "e2e", "e2ee", "confidential", "trusted"}
)


class _Catalog(NamedTuple):
    models: dict[str, dict[str, Any]]
    aliases: dict[str, str]
    fetched_at: float  # time.monotonic()
    fetched_on: datetime


_cache_lock = threading.Lock()
_catalogs: dict[str, _Catalog] = {}
# Base URL -> (time.monotonic() of the failure, whether the request had a key).
_failures: dict[str, tuple[float, bool]] = {}
_refreshing: set[str] = set()


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    # Never follow redirects, so an API key is never forwarded to another host.
    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> None:
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def _catalog_key(base_url: str | None) -> str:
    """Normalise a base URL into the key used for the catalog cache."""
    return (base_url or DEFAULT_BASE_URL).strip().rstrip("/")


def _is_loopback_host(hostname: str) -> bool:
    """Return ``True`` when *hostname* names the local machine only."""
    host = hostname.strip().lower().rstrip(".")
    if not host:
        return False
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _is_allowed_url(base_url: str) -> bool:
    """Return ``True`` when *base_url* is HTTPS or a loopback HTTP URL.

    Refuses plain remote ``http://``, ``file://``, and malformed URLs so
    neither catalog metadata nor credentials travel unencrypted over a network.
    """
    try:
        parsed = urlparse(base_url)
    except ValueError:
        return False
    hostname = parsed.hostname or ""
    if not hostname:
        return False
    if parsed.scheme == "https":
        return True
    if parsed.scheme == "http":
        return _is_loopback_host(hostname)
    return False


_can_send_credentials = _is_allowed_url


def _is_positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _is_routing_alias(model: str | None) -> bool:
    mid = str(model or "").strip().lower()
    return bool(mid) and mid.startswith(_ALIAS_PREFIXES)


def _retry_blocked(
    failure: tuple[float, bool] | None, *, has_key: bool, now: float
) -> bool:
    """Return ``True`` when a recent failed fetch rules out asking again yet.

    A failure without a key does not block a request that has one.
    """
    if failure is None:
        return False
    failed_at, failed_with_key = failure
    return now - failed_at < _CATALOG_RETRY_SECONDS and (
        failed_with_key or not has_key
    )


def _parse_decimal_rate(value: Any) -> str | None:
    """Normalise a per-token USD price value into a plain decimal string."""
    if value is None or isinstance(value, bool):
        return None
    try:
        price = Decimal(str(value).strip())
    except (InvalidOperation, TypeError, ValueError):
        return None
    if not price.is_finite() or price < 0:
        return None
    return format(price, "f")


def _parse_pricing(raw_model: Mapping[str, Any]) -> tuple[dict[str, str], bool]:
    """Extract per-token pricing from an OpenRouter/TrustedRouter model row.

    TrustedRouter publishes per-token USD strings (``prompt``, ``completion``,
    ``input_cache_read``, optional ``input_cache_write``). Returns
    ``(pricing_dict, is_range_priced)`` where ``is_range_priced`` is True for
    dynamic pool routes whose ``prompt_max`` / ``completion_max`` differs from
    the floor price.
    """
    raw_pricing = raw_model.get("pricing")
    if not isinstance(raw_pricing, Mapping):
        return {}, False

    key_map = (
        ("prompt", "prompt"),
        ("completion", "completion"),
        ("input_cache_read", "cache_read"),
        ("cache_read", "cache_read"),
        ("input_cache_write", "cache_write"),
        ("cache_write", "cache_write"),
    )
    pricing: dict[str, str] = {}
    for source, target in key_map:
        if target in pricing:
            continue
        parsed = _parse_decimal_rate(raw_pricing.get(source))
        if parsed is not None:
            pricing[target] = parsed

    range_priced = False
    for base_key, max_key in (("prompt", "prompt_max"), ("completion", "completion_max")):
        base_val = _parse_decimal_rate(raw_pricing.get(base_key))
        max_val = _parse_decimal_rate(raw_pricing.get(max_key))
        if base_val is not None and max_val is not None:
            if Decimal(max_val) != Decimal(base_val):
                range_priced = True
                break

    return pricing, range_priced


def _normalize_efforts(raw_efforts: Any) -> list[str]:
    """Normalise a list of effort labels into canonical Hermes ladder order."""
    if not isinstance(raw_efforts, list):
        return []
    seen: set[str] = set()
    for option in raw_efforts:
        value = str(option).strip().lower()
        if value in _REASONING_EFFORT_ORDER:
            seen.add(value)
    return [level for level in _REASONING_EFFORT_ORDER if level in seen]


def _clamp_reasoning_effort(effort: str, options: Any) -> str | None:
    """Resolve a requested effort against a model's supported effort levels.

    Aliases ``ultra`` to ``max``, returns the requested level when supported
    (or when the supported set is unknown), and otherwise picks the nearest
    supported level along :data:`_REASONING_EFFORT_ORDER`, breaking ties toward
    the lower (cheaper) level.
    """
    normalized = effort.strip().lower()
    if normalized == "ultra":
        normalized = "max"
    if normalized not in _REASONING_EFFORT_ORDER:
        return None

    supported = _normalize_efforts(options)
    if not supported or normalized in supported:
        return normalized

    requested_index = _REASONING_EFFORT_ORDER.index(normalized)
    return min(
        supported,
        key=lambda option: (
            abs(_REASONING_EFFORT_ORDER.index(option) - requested_index),
            _REASONING_EFFORT_ORDER.index(option) > requested_index,
        ),
    )


def _is_hidden_or_non_chat(raw_model: Mapping[str, Any]) -> bool:
    """Return ``True`` when *raw_model* should be excluded from the chat picker."""
    tr = raw_model.get("trustedrouter")
    tr_meta = tr if isinstance(tr, Mapping) else {}

    if (
        tr_meta.get("internal_only") is True
        or tr_meta.get("configuration_hidden") is True
        or tr_meta.get("synthetic_monitor") is True
    ):
        return True

    if tr_meta.get("supports_chat") is False or raw_model.get("supports_chat") is False:
        return True

    model_type = raw_model.get("type")
    if isinstance(model_type, str) and model_type.strip():
        if model_type.strip().lower() not in ("text", "chat"):
            return True

    arch = raw_model.get("architecture")
    if isinstance(arch, Mapping):
        outputs = arch.get("output_modalities")
        if isinstance(outputs, list) and outputs:
            kinds = {str(item or "").strip().lower() for item in outputs if item}
            if kinds and not (kinds & {"text", "chat"}):
                return True

    return False


def _extract_model_metadata(
    model_id: str, raw_model: Mapping[str, Any]
) -> dict[str, Any]:
    """Normalise one public chat model row into profile metadata."""
    tr = raw_model.get("trustedrouter")
    tr_meta = tr if isinstance(tr, Mapping) else {}
    tr_caps = tr_meta.get("capabilities")
    tr_caps_map = tr_caps if isinstance(tr_caps, Mapping) else {}

    raw_params = raw_model.get("supported_parameters")
    params = (
        [str(p).strip() for p in raw_params if isinstance(p, str) and p.strip()]
        if isinstance(raw_params, list)
        else []
    )
    param_set = set(params)

    arch = raw_model.get("architecture")
    input_modalities = (
        [str(m).strip().lower() for m in arch.get("input_modalities") if m]
        if isinstance(arch, Mapping) and isinstance(arch.get("input_modalities"), list)
        else []
    )

    is_alias = _is_routing_alias(model_id)

    # Tools capability
    supports_tools: bool | None = None
    if isinstance(tr_caps_map.get("tools"), bool):
        supports_tools = tr_caps_map["tools"]
    elif params:
        if "tools" in param_set:
            supports_tools = True
        elif not is_alias:
            supports_tools = False
    if is_alias and supports_tools is False:
        supports_tools = None

    # Vision capability
    supports_vision: bool | None = None
    if isinstance(tr_caps_map.get("vision"), bool):
        supports_vision = tr_caps_map["vision"]
    elif input_modalities:
        supports_vision = "image" in input_modalities

    # Reasoning capability & supported efforts
    reasoning_obj = raw_model.get("reasoning")
    reasoning_map = reasoning_obj if isinstance(reasoning_obj, Mapping) else {}
    efforts = _normalize_efforts(
        reasoning_map.get("supported_efforts")
        if isinstance(reasoning_map.get("supported_efforts"), list)
        and reasoning_map.get("supported_efforts")
        else tr_caps_map.get("reasoning_effort")
    )
    reasoning_mandatory = bool(reasoning_map.get("mandatory"))

    supports_reasoning: bool | None = None
    if (
        bool(reasoning_map)
        or bool(efforts)
        or bool({"reasoning", "reasoning_effort"} & param_set)
    ):
        supports_reasoning = True
    elif params and not is_alias:
        supports_reasoning = False

    # Context window
    context_length = raw_model.get("context_length")
    if not _is_positive_int(context_length):
        top_provider = raw_model.get("top_provider")
        if isinstance(top_provider, Mapping):
            context_length = top_provider.get("context_length")
    if not _is_positive_int(context_length):
        context_length = None

    pricing, range_priced = _parse_pricing(raw_model)

    return {
        "context_length": context_length,
        "pricing": pricing,
        "range_priced": range_priced,
        "supports_tools": supports_tools,
        "supports_vision": supports_vision,
        "supports_reasoning": supports_reasoning,
        "reasoning_efforts": efforts,
        "reasoning_mandatory": reasoning_mandatory,
        "supported_parameters": params,
    }


def _parse_catalog(payload: Any) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """Normalise a ``GET /v1/models`` response into ``(models, aliases)``.

    Filters out internal, hidden, synthetic-monitor, and non-chat/non-text rows
    while preserving API order and collecting ``trustedrouter.aliases`` (such
    as ``nyte/*`` presets) for all public chat models.
    """
    if isinstance(payload, list):
        data = payload
    elif isinstance(payload, Mapping):
        data = payload.get("data")
    else:
        return {}, {}

    if not isinstance(data, list):
        return {}, {}

    models: dict[str, dict[str, Any]] = {}
    aliases: dict[str, str] = {}

    for raw_model in data:
        if not isinstance(raw_model, Mapping):
            continue
        raw_id = raw_model.get("id")
        if not isinstance(raw_id, str) or not raw_id.strip():
            continue
        if _is_hidden_or_non_chat(raw_model):
            continue

        model_id = raw_id.strip()
        models[model_id] = _extract_model_metadata(model_id, raw_model)

        tr = raw_model.get("trustedrouter")
        if isinstance(tr, Mapping) and isinstance(tr.get("aliases"), list):
            for raw_alias in tr["aliases"]:
                if isinstance(raw_alias, str) and raw_alias.strip():
                    alias_id = raw_alias.strip()
                    if alias_id != model_id and alias_id not in aliases:
                        aliases[alias_id] = model_id

    # Drop any alias that also appears as a primary model id.
    for mid in list(aliases):
        if mid in models:
            aliases.pop(mid, None)

    return models, aliases


def _lookup_catalog(
    catalog: _Catalog | None, model: str | None
) -> dict[str, Any] | None:
    """Return one model's metadata from *catalog* by exact id or alias."""
    if catalog is None or not model:
        return None
    mid = str(model).strip()
    if not mid:
        return None
    direct = catalog.models.get(mid)
    if direct is not None:
        return direct
    canonical = catalog.aliases.get(mid)
    if canonical:
        return catalog.models.get(canonical)
    return None


def _capability_entry(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Map one parsed metadata record onto Hermes's ``model_capabilities`` schema."""
    entry: dict[str, Any] = {}
    for key in ("supports_tools", "supports_vision", "supports_reasoning"):
        value = metadata.get(key)
        if isinstance(value, bool):
            entry[key] = value
    ctx = metadata.get("context_length")
    if _is_positive_int(ctx):
        entry["context_window"] = ctx
    return entry


def _model_capabilities(
    models: Mapping[str, Mapping[str, Any]],
    aliases: Mapping[str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Build Hermes's ``model_capabilities`` map for all models and aliases.

    Flags the catalog does not report are omitted so Hermes treats them as
    unknown rather than false.
    """
    result: dict[str, dict[str, Any]] = {}
    for model_id, metadata in models.items():
        entry = _capability_entry(metadata)
        if entry:
            result[model_id] = entry
    for alias_id, canonical_id in (aliases or {}).items():
        if alias_id not in result and canonical_id in result:
            result[alias_id] = dict(result[canonical_id])
    return result


def _prompt_price_decimal(metadata: Mapping[str, Any]) -> Decimal | None:
    pricing = metadata.get("pricing")
    if not isinstance(pricing, Mapping):
        return None
    raw = pricing.get("prompt")
    if raw is None:
        return None
    try:
        return Decimal(str(raw))
    except (InvalidOperation, TypeError, ValueError):
        return None


def _cheapest(
    models: Mapping[str, Mapping[str, Any]], *, vision: bool
) -> str | None:
    """Return the cheapest concrete tool-calling model, optionally image-capable."""
    candidates: list[tuple[Decimal, str]] = []
    for mid, meta in models.items():
        if _is_routing_alias(mid):
            continue
        if meta.get("supports_tools") is not True:
            continue
        if vision and meta.get("supports_vision") is not True:
            continue
        price = _prompt_price_decimal(meta)
        sort_price = price if price is not None else Decimal("Infinity")
        candidates.append((sort_price, mid))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]))
    return candidates[0][1]


def _usage_cost_usd(pricing: Mapping[str, str], usage: Any) -> Decimal | None:
    """Price one response's token usage from per-token USD rates, as Hermes does.

    Returns ``None`` when tokens of some kind were used but the model has no
    rate for them, so the cost reads as unknown rather than undercounted.
    """
    amount = Decimal(0)
    for tokens_field, rate_key in (
        ("input_tokens", "prompt"),
        ("output_tokens", "completion"),
        ("cache_read_tokens", "cache_read"),
        ("cache_write_tokens", "cache_write"),
    ):
        tokens = getattr(usage, tokens_field, 0) or 0
        rate = pricing.get(rate_key)
        if rate is None:
            if tokens:
                return None
            continue
        try:
            amount += Decimal(tokens) * Decimal(rate)
        except (InvalidOperation, TypeError, ValueError):
            return None
    return amount


def _cost_label(amount: Decimal) -> str:
    """Format a cost the way Hermes does: ``$0.00``, ``~$0.0046`` or ``~$1.23``."""
    if amount == 0:
        return "$0.00"
    if amount < _SUBCENT:
        label = f"~${amount:.4f}"
        return label if label != "~$0.0000" else "~$<0.0001"
    return f"~${amount:.2f}"


def _read_secret(name: str) -> str | None:
    """Read a profile-scoped setting through Hermes's ``agent.secret_scope``."""
    try:
        from agent.secret_scope import UnscopedSecretError, get_secret
    except ImportError:
        return None
    try:
        value = get_secret(name)
    except UnscopedSecretError:
        return None
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def _fetch(
    base_url: str,
    api_key: str | None,
    headers: Mapping[str, str] | None,
    timeout: float,
) -> tuple[dict[str, dict[str, Any]], dict[str, str]] | None:
    """Fetch and parse ``GET {base_url}/models``.

    Allows only HTTPS or loopback HTTP base URLs, never follows redirects,
    attaches Bearer auth only when *api_key* is provided, and rejects responses
    exceeding :data:`_MAX_CATALOG_BYTES`. Returns ``None`` on any error.
    """
    if not _is_allowed_url(base_url):
        logger.debug(
            "TrustedRouter catalog fetch refused for non-HTTPS/non-loopback URL: %s",
            base_url,
        )
        return None

    request = urllib.request.Request(f"{base_url}/models")
    if api_key and _can_send_credentials(base_url):
        request.add_header("Authorization", f"Bearer {api_key}")
    request.add_header("Accept", "application/json")
    request.add_header("User-Agent", f"hermes-trustedrouter/{__version__}")
    for key, value in (headers or {}).items():
        request.add_header(key, value)

    try:
        with _OPENER.open(request, timeout=timeout) as response:
            raw = response.read(_MAX_CATALOG_BYTES + 1)
        if len(raw) > _MAX_CATALOG_BYTES:
            raise ValueError("TrustedRouter catalog response is too large")
        return _parse_catalog(json.loads(raw.decode("utf-8")))
    except Exception as exc:
        logger.debug("TrustedRouter catalog fetch from %s failed: %s", base_url, exc)
        return None


trustedrouter: Any | None = None

try:
    from providers import register_provider
    from providers.base import ProviderProfile
except ImportError:
    # Keep package metadata importable outside the Hermes Python environment.
    pass
else:

    class TrustedRouterProfile(ProviderProfile):
        """TrustedRouter — hardware-attested, privacy-enforced LLM router."""

        def _base(self, base_url: str | None) -> str:
            if base_url and base_url.strip():
                return _catalog_key(base_url)
            env_base = _read_secret("TRUSTEDROUTER_BASE_URL")
            if env_base:
                return _catalog_key(env_base)
            return _catalog_key(self.base_url or DEFAULT_BASE_URL)

        def _api_key(self) -> str | None:
            """Return the TrustedRouter API key for the active Hermes profile."""
            return _read_secret("TRUSTEDROUTER_API_KEY")

        def _min_privacy(self) -> str | None:
            """Return the optional ``TRUSTEDROUTER_MIN_PRIVACY`` floor if valid."""
            raw = _read_secret("TRUSTEDROUTER_MIN_PRIVACY")
            if not raw:
                return None
            normalized = raw.lower()
            if normalized in _VALID_MIN_PRIVACY:
                return normalized
            logger.warning(
                "Ignoring unrecognized TRUSTEDROUTER_MIN_PRIVACY value %r (expected one of %s)",
                raw,
                ", ".join(sorted(_VALID_MIN_PRIVACY)),
            )
            return None

        def _fetch_catalog(
            self,
            *,
            api_key: str | None = None,
            base_url: str | None = None,
            timeout: float = _CATALOG_TIMEOUT_SECONDS,
            force_refresh: bool = False,
        ) -> _Catalog | None:
            """Return the catalog for *base_url*, fetching it when cold or stale.

            Blocks on the network, so only hooks allowed to do I/O call it.
            Serves a cached catalog younger than :data:`_CATALOG_TTL_SECONDS`,
            applies :data:`_CATALOG_RETRY_SECONDS` backoff after failures, and
            falls back to the last good catalog while TrustedRouter is down.
            """
            base = self._base(base_url)
            if not base:
                return None
            if api_key and not _can_send_credentials(base):
                api_key = None

            with _cache_lock:
                cached = _catalogs.get(base)
                failure = _failures.get(base)
            now = time.monotonic()
            if not force_refresh:
                if cached and now - cached.fetched_at < _CATALOG_TTL_SECONDS:
                    return cached
                if _retry_blocked(failure, has_key=bool(api_key), now=now):
                    return cached

            fetched = _fetch(base, api_key, self.default_headers, timeout)
            with _cache_lock:
                if fetched is None:
                    _failures[base] = (time.monotonic(), bool(api_key))
                    return cached
                models, aliases = fetched
                catalog = _Catalog(
                    models, aliases, time.monotonic(), datetime.now(UTC)
                )
                _catalogs[base] = catalog
                _failures.pop(base, None)

            # Older Hermes releases have no model_capabilities field.
            capabilities = getattr(self, "model_capabilities", None)
            if isinstance(capabilities, dict):
                capabilities.update(_model_capabilities(models, aliases))
            return catalog

        def _cached_catalog(self, base_url: str | None) -> _Catalog | None:
            """Return the cached catalog for *base_url* without blocking I/O.

            When missing or stale, kicks off a single background refresh and
            answers immediately from what is already cached.
            """
            base = self._base(base_url)
            if not base:
                return None
            with _cache_lock:
                cached = _catalogs.get(base)
            if (
                cached is None
                or time.monotonic() - cached.fetched_at >= _CATALOG_TTL_SECONDS
            ):
                self._refresh_in_background(base)
            return cached

        def _refresh_in_background(self, base: str) -> None:
            """Fetch *base*'s catalog on a daemon thread, one at a time per URL."""
            if not _is_allowed_url(base):
                return
            api_key = self._api_key()
            if api_key and not _can_send_credentials(base):
                api_key = None
            with _cache_lock:
                if base in _refreshing or _retry_blocked(
                    _failures.get(base),
                    has_key=bool(api_key),
                    now=time.monotonic(),
                ):
                    return
                _refreshing.add(base)

            def refresh() -> None:
                try:
                    self._fetch_catalog(
                        api_key=api_key, base_url=base, force_refresh=True
                    )
                finally:
                    with _cache_lock:
                        _refreshing.discard(base)

            try:
                threading.Thread(
                    target=refresh,
                    name="trustedrouter-catalog-refresh",
                    daemon=True,
                ).start()
            except RuntimeError as exc:
                logger.debug(
                    "Could not start the TrustedRouter catalog refresh: %s", exc
                )
                with _cache_lock:
                    _refreshing.discard(base)

        def _any_cached(
            self, model: str | None
        ) -> tuple[dict[str, Any] | None, _Catalog | None]:
            """Find *model* in any cached catalog, the active base URL's first."""
            default_base = self._base(None)
            with _cache_lock:
                catalogs = [_catalogs.get(default_base), *_catalogs.values()]
            for catalog in catalogs:
                metadata = _lookup_catalog(catalog, model) if catalog else None
                if metadata is not None:
                    return metadata, catalog
            return None, None

        def build_extra_body(
            self, *, session_id: str | None = None, **context: Any
        ) -> dict[str, Any]:
            """Return TrustedRouter ``extra_body`` routing controls.

            Forwards explicit ``provider_preferences`` when supplied and
            applies ``TRUSTEDROUTER_MIN_PRIVACY`` (e.g. ``zdr``, ``e2e``,
            ``confidential``) as ``provider.min_privacy`` when not already set.
            """
            del session_id
            prefs = context.get("provider_preferences")
            provider: dict[str, Any] = dict(prefs) if isinstance(prefs, Mapping) else {}

            min_privacy = self._min_privacy()
            if min_privacy:
                provider.setdefault("min_privacy", min_privacy)

            return {"provider": provider} if provider else {}

        def supported_reasoning_efforts(
            self, model: str | None
        ) -> tuple[str, ...] | None:
            """Declared reasoning-effort vocabulary for *model* (cache-only).

            Returns ``None`` for routing aliases, unknown models, or a cold
            cache; ``()`` when the catalog declares *model* takes no reasoning
            parameters; or the supported effort tuple when published.
            """
            mid = str(model or "").strip()
            if not mid or _is_routing_alias(mid):
                return None
            catalog = self._cached_catalog(None)
            metadata = _lookup_catalog(catalog, mid)
            if metadata is None:
                return None
            if metadata.get("supports_reasoning") is False:
                return ()
            efforts = metadata.get("reasoning_efforts")
            if isinstance(efforts, list) and efforts:
                return tuple(efforts)
            return None

        def build_api_kwargs_extras(
            self,
            *,
            reasoning_config: dict | None = None,
            supports_reasoning: bool = False,
            model: str | None = None,
            base_url: str | None = None,
            **context: Any,
        ) -> tuple[dict[str, Any], dict[str, Any]]:
            """Translate Hermes reasoning controls for TrustedRouter.

            Reads the cached catalog only (starting a background refresh when
            cold or stale). Omits reasoning fields for models the catalog
            declares as non-reasoning, clamps effort levels against published
            ``supported_efforts``, and avoids sending disable payloads to
            reasoning-mandatory models that reject them.
            """
            del context
            catalog = self._cached_catalog(base_url)
            if not supports_reasoning:
                return {}, {}

            is_alias = _is_routing_alias(model)
            metadata = None if is_alias else _lookup_catalog(catalog, model)
            if metadata is not None and metadata.get("supports_reasoning") is False:
                return {}, {}

            efforts = (
                metadata.get("reasoning_efforts")
                if isinstance(metadata, Mapping)
                else None
            )
            mandatory = bool(
                metadata.get("reasoning_mandatory")
                if isinstance(metadata, Mapping)
                else False
            )

            if reasoning_config is None:
                default_effort = (
                    _clamp_reasoning_effort("medium", efforts)
                    if efforts
                    else "medium"
                )
                return {"reasoning": {"enabled": True, "effort": default_effort}}, {}

            if not isinstance(reasoning_config, Mapping):
                return {}, {}

            cfg = dict(reasoning_config)
            raw_effort = str(cfg.get("effort") or "").strip().lower()
            disabling = cfg.get("enabled") is False or raw_effort == "none"

            if disabling:
                if mandatory and (not efforts or "none" not in efforts):
                    return {}, {}
                return {"reasoning": cfg}, {}

            if raw_effort and efforts:
                clamped = _clamp_reasoning_effort(raw_effort, efforts)
                if clamped:
                    cfg["effort"] = clamped

            return {"reasoning": cfg}, {}

        def fetch_models(
            self,
            *,
            api_key: str | None = None,
            base_url: str | None = None,
            timeout: float = _CATALOG_TIMEOUT_SECONDS,
        ) -> list[str] | None:
            """Return all public chat models and aliases from ``GET /v1/models``.

            Preserves TrustedRouter's listing order (routing presets first,
            then upstream models) and appends unique aliases (e.g. ``nyte/*``).
            """
            catalog = self._fetch_catalog(
                api_key=api_key or self._api_key(),
                base_url=base_url,
                timeout=timeout,
            )
            if catalog is None or not catalog.models:
                return None

            ordered = list(catalog.models)
            for alias_id in catalog.aliases:
                if alias_id not in catalog.models:
                    ordered.append(alias_id)
            return ordered or None

        def live_context_length(
            self, model: str, *, api_key: str = "", base_url: str = ""
        ) -> int | None:
            """Return *model*'s context window from TrustedRouter's live catalog."""
            catalog = self._fetch_catalog(
                api_key=api_key or self._api_key(),
                base_url=base_url or None,
            )
            metadata = _lookup_catalog(catalog, model)
            context_length = metadata.get("context_length") if metadata else None
            return context_length if _is_positive_int(context_length) else None

        def get_usage_cost(self, model: str, usage: Any) -> Any | None:
            """Estimate a response's cost from TrustedRouter's per-token rates.

            Reads the in-memory catalog cache only. Returns ``None`` when the
            cache is cold, the model is unknown, pricing is a dynamic pool
            range (``prompt_max != prompt``), or a used token bucket has no
            published rate.
            """
            metadata, catalog = self._any_cached(model)
            if not metadata or catalog is None or metadata.get("range_priced"):
                return None
            pricing = metadata.get("pricing")
            if not pricing:
                return None
            amount = _usage_cost_usd(pricing, usage)
            if amount is None:
                return None

            from agent.usage_pricing import CostResult

            return CostResult(
                amount_usd=amount,
                status="estimated",
                source="provider_models_api",
                label=_cost_label(amount),
                fetched_at=catalog.fetched_on,
                pricing_version="trustedrouter-models-api",
            )

        def resolve_aux_model(self, *, vision: bool = False) -> str:
            """Cheap tier for auxiliary work, resolved dynamically.

            Text auxiliary tasks route through ``trustedrouter/cheap`` so the
            provider tracks new cheap models without a plugin release. Vision
            auxiliary tasks pick the cheapest tool-capable image model from
            the cached live catalog.
            """
            if not vision:
                return "trustedrouter/cheap"
            catalog = self._cached_catalog(None)
            if catalog is None:
                return ""
            return _cheapest(catalog.models, vision=True) or ""

        def default_vision_model(self) -> str | None:
            """Cheapest tool-capable vision model in the cached catalog."""
            catalog = self._cached_catalog(None)
            if catalog is None:
                return None
            return _cheapest(catalog.models, vision=True)

        def invalidate_catalog_cache(self) -> None:
            """Drop cached catalogs so the next lookup fetches a fresh one."""
            with _cache_lock:
                _catalogs.clear()
                _failures.clear()

    trustedrouter = TrustedRouterProfile(
        name="trustedrouter",
        aliases=(
            "tr",
            "trusted-router",
            "trustedrouter.com",
            "api.trustedrouter.com",
            "quillrouter",
            "quill-router",
            "nyte",
        ),
        display_name="TrustedRouter",
        description=(
            "TrustedRouter — hardware-attested, privacy-enforced "
            "OpenAI-compatible router across 500+ models"
        ),
        signup_url="https://trustedrouter.com/",
        env_vars=("TRUSTEDROUTER_API_KEY", "TRUSTEDROUTER_BASE_URL"),
        base_url=DEFAULT_BASE_URL,
        models_url=f"{DEFAULT_BASE_URL}/models",
        auth_type="api_key",
        supports_vision=True,
        default_aux_model="trustedrouter/cheap",
        # Server-resolved routing presets: they never retire, so an offline
        # picker still reaches a live model across every privacy and cost tier.
        fallback_models=(
            "trustedrouter/auto",
            "trustedrouter/zdr",
            "trustedrouter/e2e",
            "trustedrouter/confidential",
            "trustedrouter/trusted",
            "trustedrouter/fast",
            "trustedrouter/cheap",
            "trustedrouter/free",
        ),
    )

    # Directory plugins register on import of their __init__.py.
    register_provider(trustedrouter)


def register(_context: object | None = None) -> None:
    """Register the TrustedRouter profile with the host Hermes process."""
    if trustedrouter is None:
        raise RuntimeError(
            "Hermes Agent is not importable. Install this plugin inside a "
            "Hermes Agent environment."
        )
    register_provider(trustedrouter)


__all__ = ("__version__", "register", "trustedrouter")
