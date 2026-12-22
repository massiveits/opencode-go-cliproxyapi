## Unreleased

### Fixed

- Preserve the OpenCode Go catalog `limit.input` value in registered model metadata as `InputTokenLimit`. The plugin logs a warning for invalid values and leaves the field at zero.

## What's Changed

### Changes

- Restore namespaced tool identity on the native Responses passthrough path: flattened wire names such as `mcp__cua_repl__js` now come back as leaf name plus `namespace` on non-streaming outputs, `response.output_item.added`/`.done`, `response.function_call_arguments.done`, and the terminal `response.completed` output, so Codex can dispatch them instead of rejecting with `unsupported call`.

## Upgrade Notes

- Replace the old plugin binary with the new release binary.
- Restart CLIProxyAPI after replacing the plugin.

**Full Changelog**: https://github.com/massiveits/opencode-go-cliproxyapi/compare/v0.2.4...v0.2.5
