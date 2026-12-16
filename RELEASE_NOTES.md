## What's Changed

### Changes

- Restore namespaced tool identity on the native Responses passthrough path: flattened wire names such as `mcp__cua_repl__js` now come back as leaf name plus `namespace` on non-streaming outputs, `response.output_item.added`/`.done`, `response.function_call_arguments.done`, and the terminal `response.completed` output, so Codex can dispatch them instead of rejecting with `unsupported call`.
- Route models from the upstream `/models` catalog by `recommended_api` instead of hardcoded model-family prefixes. `chat-completions`, `messages`, and `responses` map directly; `interactions` routes to `/v1/chat/completions`; missing, `null`, or unsupported `recommended_api` values exclude the model from the routable catalog unless a `route-overrides` entry is configured.
- Remove the built-in `prefixRoutes` compatibility table. `route-overrides` now take priority over `recommended_api` catalog routing and can rescue models with unsupported or missing `recommended_api`.
- Include the quoted unsupported-model list directly in the catalog refresh warning message so exclusions remain visible in the CPA journal even when structured log fields are dropped.

## Upgrade Notes

- Replace the old plugin binary with the new release binary.
- Restart CLIProxyAPI after replacing the plugin.

**Full Changelog**: https://github.com/massiveits/opencode-go-cliproxyapi/compare/v0.2.3...v0.2.4
