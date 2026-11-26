"""Stub Hermes modules so the plugin tests run cleanly without a Hermes install."""

from __future__ import annotations

import importlib.util
import sys
import types
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
PLUGIN_DIR = ROOT / "plugins" / "model-providers" / "trustedrouter"
PLUGIN_INIT = PLUGIN_DIR / "__init__.py"


class _Response:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def read(self, size: int = -1) -> bytes:
        return self._body if size < 0 else self._body[:size]


class _StubProfile:
    """Stand-in for providers.base.ProviderProfile — stores kwargs as attributes."""

    def __init__(self, **kwargs: Any) -> None:
        self.default_headers: dict[str, str] = {}
        self.model_capabilities: dict[str, dict[str, Any]] = {}
        self.__dict__.update(kwargs)

    def fetch_models(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 8.0,
    ) -> list[str] | None:
        return None

    def resolve_aux_model(self, *, vision: bool = False) -> str:
        return ""

    def default_vision_model(self) -> str | None:
        return None

    def supported_reasoning_efforts(self, model: str | None) -> tuple[str, ...] | None:
        return None


@dataclass(frozen=True)
class StubCostResult:
    amount_usd: Decimal | None
    status: str
    source: str
    label: str
    fetched_at: datetime | None = None
    pricing_version: str | None = None
    notes: tuple[str, ...] = ()


class StubUnscopedSecretError(RuntimeError):
    pass


@pytest.fixture
def harness(monkeypatch: pytest.MonkeyPatch):
    """Import the plugin fresh against fake Hermes modules, HTTP opener, and threads."""
    registered: list[Any] = []

    providers_mod = types.ModuleType("providers")
    providers_mod.register_provider = registered.append  # type: ignore[attr-defined]
    base_mod = types.ModuleType("providers.base")
    base_mod.ProviderProfile = _StubProfile  # type: ignore[attr-defined]
    providers_mod.base = base_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "providers", providers_mod)
    monkeypatch.setitem(sys.modules, "providers.base", base_mod)

    state = types.SimpleNamespace(
        registered=registered,
        requests=[],
        pending=[],
        response=None,
        secrets={},
        unscoped_secret=False,
        cost_result_cls=StubCostResult,
    )

    def _get_secret(name: str, default: Any = None) -> Any:
        if state.unscoped_secret:
            raise StubUnscopedSecretError(name)
        return state.secrets.get(name, default)

    secret_scope_mod = types.ModuleType("agent.secret_scope")
    secret_scope_mod.UnscopedSecretError = StubUnscopedSecretError  # type: ignore[attr-defined]
    secret_scope_mod.get_secret = _get_secret  # type: ignore[attr-defined]

    usage_pricing_mod = types.ModuleType("agent.usage_pricing")
    usage_pricing_mod.CostResult = StubCostResult  # type: ignore[attr-defined]

    agent_mod = types.ModuleType("agent")
    agent_mod.secret_scope = secret_scope_mod  # type: ignore[attr-defined]
    agent_mod.usage_pricing = usage_pricing_mod  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "agent", agent_mod)
    monkeypatch.setitem(sys.modules, "agent.secret_scope", secret_scope_mod)
    monkeypatch.setitem(sys.modules, "agent.usage_pricing", usage_pricing_mod)

    spec = importlib.util.spec_from_file_location("_tr_plugin_under_test", PLUGIN_INIT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert len(registered) == 1, f"expected one register_provider call, got {len(registered)}"

    state.module = module
    state.profile = registered[0]
    state.real_opener = module._OPENER

    class FakeOpener:
        def open(self, req: urllib.request.Request, timeout: float) -> _Response:
            state.requests.append(
                types.SimpleNamespace(
                    url=req.full_url,
                    authorization=req.get_header("Authorization"),
                    user_agent=req.get_header("User-agent"),
                    timeout=timeout,
                )
            )
            if state.response is None:
                raise OSError("no catalog response configured")
            if isinstance(state.response, BaseException):
                raise state.response
            return _Response(state.response)

    class FakeThread:
        def __init__(self, *, target: Any, name: str, daemon: bool) -> None:
            self.target = target
            self.name = name
            self.daemon = daemon

        def start(self) -> None:
            state.pending.append(self.target)

    def run_background() -> None:
        while state.pending:
            state.pending.pop(0)()

    state.run_background = run_background
    monkeypatch.setattr(module, "_OPENER", FakeOpener())
    monkeypatch.setattr(module, "threading", types.SimpleNamespace(Thread=FakeThread))

    yield state


@pytest.fixture
def clock(harness, monkeypatch: pytest.MonkeyPatch):
    now = [1_000.0]
    monkeypatch.setattr(
        harness.module, "time", types.SimpleNamespace(monotonic=lambda: now[0])
    )

    def advance(seconds: float) -> None:
        now[0] += seconds

    return types.SimpleNamespace(advance=advance)
