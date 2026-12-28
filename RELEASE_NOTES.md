## Empty responses on Chat Completions and Messages models

### Bug Fixes

- Read context/output limits and modalities from the nested `limit` and `modalities` objects in the OpenCode Go `/models` catalog, so registered models carry them again. Flat fields remain a fallback; malformed or non-positive values are ignored with a diagnostic. Without the limits, clients fell back to small output caps (from upstream v0.2.3).
- Preserve DeepSeek `reasoning_content` across Responses tool turns on Chat Completions routes: streamed and non-streamed responses return it as a reasoning output item, which is restored to the matching assistant turn on replay. Assistant turns with no recoverable reasoning send an empty `reasoning_content` to DeepSeek models. Foreign reasoning summaries and encrypted reasoning are not replayed as full reasoning. (from upstream v0.2.3)
- End responses that hit the output token limit with `response.incomplete` and `incomplete_details.reason: max_output_tokens` on Chat Completions and Messages routes (non-streaming responses carry the same details). They were sent as `response.completed` without a reason, so OpenCode treated them as normal empty responses and stopped with `Response remained empty after two continuations`.

## Native quota provider

### Changes

- The plugin is now a CLIProxyAPI quota provider. Management Center reads OpenCode Go quota from `POST /v8/management/plugins/opencode-go-cliproxyapi/quota` (or `/v0/management/...`) with the credential's `auth_index`, the same way it reads quota for other plugins.
- Quota is returned as buckets `5h`, `weekly`, and `monthly` with `remainingFraction` and `resetTime`. The Go plan is returned as `subscription.plan`, and the subscriber email is still saved to the credential's auth file.
- Remove the `OpenCode Go Quota` page and the `/v0/management/plugins/opencode-go-cliproxyapi/quota-usage` route. CLIProxyAPI v8 only serves plugin-declared routes under `/v0/management`, so Management Center builds that use `/v8/management` could not reach them.

### Upgrade

- Requires a Management Center build that reads OpenCode Go quota through the plugin quota API. Older builds that call `quota-usage` show quota errors.
- Replace the plugin binary and restart CLIProxyAPI.

## What's Changed

Full OpenAI Codex CLI support across all models: multi-agent namespaces, custom programmatic tools (`exec`), tool call results, and reasoning efforts are fully functional.

### New Models

- Add Gemini support through OpenCode Go's native Gemini API (`/v1/models/{model}:generateContent`), starting with `gemini-4-argon-contributor`. Chat Completions, Messages, and Responses clients are translated with CLIProxyAPI's built-in Gemini translators, including tool calls, thought signatures, and Codex custom tools. Gemini 4 Argon Contributor requires the workspace Privacy setting that allows paid endpoints that train on request data.
- Route `space-bunny`, `step-*`, and `cat-jam-*` models to Chat Completions.
- The default `base-url` is now `https://opencode.ai/inference/go/v1`, the only base that serves Gemini models. Configs that set `base-url` to `/zen/go/v1` keep working for the other protocols.

### Bug Fixes

- Fix missing Responses stream item lifecycle completion events (output_text.done, content_part.done, function_call_arguments.done, output_item.done) prior to response.completed, resolving dropped assistant output and tool calls in OpenAI Codex CLI and strict Responses clients.
- Fix handling of in-history messages with role: "system" across protocol adapters without rejecting them as unsupported roles or forwarding invalid turn roles to upstream providers that require alternating user/assistant turns.
- Fix handling of multi-part content arrays in function_call_output.output under /v1/responses decoding.
- Fix upstream HTTP >= 400 error propagation in streaming and non-streaming requests by reading and extracting the upstream error payload instead of discarding it with generic fallback errors.
- Add two-way Responses tool namespace and additional_tools translation: merge dynamic declarations from input items (type: "additional_tools"), unroll client-side grouping tools (type: "namespace") into qualified wire names for upstream models, and restore original tool names and namespaces across non-streaming output and streaming SSE events for OpenAI Codex CLI and multi-agent harnesses.
- Add Codex custom tool support on Chat Completions and Messages routes: custom tools (`type: "custom"`, e.g. `exec`, `apply_patch`) are declared as functions taking one `input` string, `custom_tool_call` history is replayed as function calls, and returned calls are restored as `custom_tool_call` items with `response.custom_tool_call_input.delta`/`.done` events.
- With `strip-hosted-web-search` enabled (the default), `tool_search` and `image_generation` are removed alongside hosted web search on translated routes.
- Remove local reasoning effort validation across request translators: allow client-declared reasoning effort levels (e.g. `xhigh`, `max`, and unlisted levels) to pass through transparently to upstream endpoints without local gatekeeping in `chatcompletions`, `responses`, and `messages` adapters.
- Normalize requests for non-GPT native Responses models (e.g. `muse-spark`, `grok`): unroll namespaces, convert custom tools and their history into function calls, sanitize `web_search` definitions, and drop historical `reasoning`/`compaction` items whose encrypted content is tied to another account. Flattened and custom calls are restored in responses. Native GPT models (e.g. `gpt-6-luna`) keep transparent passthrough.


## Upgrade Notes

- The plugin is now built against the CLIProxyAPI v8 SDK (v8.0.29, plugin ABI schema 6) and requires CLIProxyAPI v8. v7 hosts reject it.
- Replace the old plugin binary with the new release binary.
- Restart CLIProxyAPI after replacing the plugin.
- Hard-refresh Management Center if the plugin page looks stale.

**Full Changelog**: https://github.com/massiveits/opencode-go-cliproxyapi/compare/v0.1.9...v0.1.10