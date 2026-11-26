# hermes-trustedrouter

A standalone [Hermes Agent](https://github.com/NousResearch/hermes-agent) model
provider plugin for [TrustedRouter](https://trustedrouter.com), a
hardware-attested, privacy-enforced OpenAI/OpenRouter-compatible LLM router
running inside Google Confidential Space TEEs.

Per the Hermes plugin policy, third-party providers ship as standalone plugins
rather than in the Hermes core tree. This repository packages TrustedRouter as
a zero-dependency Hermes `>=0.22.6` model-provider plugin.

## Requirements

Hermes Agent `>=0.22.6`.

## Install

From the [Hermes plugin catalog](https://hermes-agent.nousresearch.com/docs/user-guide/features/plugin-catalog):

```bash
hermes plugins install trustedrouter
```

Or directly from GitHub:

```bash
hermes plugins install Lore-Hex/hermes-trustedrouter#plugins/model-providers/trustedrouter
```

To pin a GitHub install, add `--ref` with a full 40-character commit SHA.

Or copy / symlink the plugin directory manually into `$HERMES_HOME` (defaults to `~/.hermes`):

```bash
git clone https://github.com/Lore-Hex/hermes-trustedrouter
mkdir -p "${HERMES_HOME:-$HOME/.hermes}/plugins/model-providers"
cp -r hermes-trustedrouter/plugins/model-providers/trustedrouter \
  "${HERMES_HOME:-$HOME/.hermes}/plugins/model-providers/"
```

Add your API key from [trustedrouter.com](https://trustedrouter.com/):

```bash
# ~/.hermes/.env
TRUSTEDROUTER_API_KEY=your-key-here
```

## Use

```bash
hermes --provider trustedrouter --model trustedrouter/auto
```

Or in `~/.hermes/config.yaml`:

```yaml
model:
  provider: trustedrouter
  default: trustedrouter/auto
```

Aliases: `tr`, `trusted-router`, `trustedrouter.com`, `api.trustedrouter.com`,
`quillrouter`, `quill-router`, `nyte`.

Optional profile environment variables (read via `agent.secret_scope.get_secret`):

- `TRUSTEDROUTER_BASE_URL` — override `https://api.trustedrouter.com/v1` (HTTPS or loopback HTTP only).
- `TRUSTEDROUTER_MIN_PRIVACY` — set a hard, fail-closed `provider.min_privacy` floor on every request (`zdr`, `e2e`, `confidential`, `trusted`, `no_store`).

## What it provides

- **Full live model catalog (~500+ public chat models):** fetches
  `GET {base_url}/models`, filters out internal, hidden, synthetic-monitor, and
  non-chat rows, and exposes all public chat models plus `trustedrouter/*` and
  `nyte/*` routing presets (`trustedrouter/auto`, `/zdr`, `/e2e`,
  `/confidential`, `/trusted`, `/fast`, `/cheap`, `/free`).
- **Context windows, capabilities, and cost estimates:** populates
  `live_context_length`, `model_capabilities` (`supports_tools`,
  `supports_vision`, `supports_reasoning`, `context_window`), and
  `get_usage_cost` from TrustedRouter's per-token USD pricing.
- **Per-model reasoning controls:** clamps `reasoning.effort` against each
  model's catalog-published `supported_efforts`, omits reasoning fields for
  declared non-reasoning models, avoids disable payloads on reasoning-mandatory
  models, and never applies negative capability verdicts to dynamic routing
  aliases (`trustedrouter/*`, `nyte/*`).
- **Dynamic auxiliary & vision routing:** routes text auxiliary calls to
  `trustedrouter/cheap` and selects the cheapest tool-capable vision model from
  the cached live catalog.
- **Cache refresh:** 5-minute in-memory TTL per endpoint, 60-second failure
  backoff, non-blocking background refresh on request paths, and
  `invalidate_catalog_cache` for `/model --refresh`.

Everything uses Hermes's documented `ProviderProfile` hooks and public APIs —
no tools, hooks, middleware, core overrides, or external Python dependencies.

## Privacy and network access

- Hermes sends prompts, tool definitions, tool results, and
  `TRUSTEDROUTER_API_KEY` to `api.trustedrouter.com` (or
  `TRUSTEDROUTER_BASE_URL` if set).
- TrustedRouter terminates prompt TLS inside a hardware-attested Google
  Confidential Space enclave (published measurements and verification guide:
  [trustedrouter.com/trust](https://trustedrouter.com/trust)) and forwards each
  request to the selected upstream provider according to the chosen model/preset
  and any `TRUSTEDROUTER_MIN_PRIVACY` floor (failing closed when no route meets
  the floor).
- The plugin downloads TrustedRouter's public model catalog (`GET /v1/models`)
  when Hermes lists models or looks up a context window, and on a short-lived
  background thread when a request finds the cached copy missing or older than
  5 minutes.
- The catalog is kept in memory only. Requests and credentials are allowed only
  over HTTPS or loopback HTTP, catalog responses are size-bounded, and HTTP
  redirects are never followed.
- No telemetry, shell commands, file reads or writes, self-updating code, or
  external Python dependencies.

## Test

```bash
pip install pytest
pytest
```

The test suite stubs Hermes's `providers` and `agent` modules, so it runs
offline without a Hermes installation.

## License

MIT
