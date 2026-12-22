## What's Changed

### Changes

- Restore namespaced tool identity on the native Responses passthrough path: flattened wire names such as `mcp__cua_repl__js` now come back as leaf name plus `namespace` on non-streaming outputs, `response.output_item.added`/`.done`, `response.function_call_arguments.done`, and the terminal `response.completed` output, so Codex can dispatch them instead of rejecting with `unsupported call`.
- Normalize catalog modality metadata to the coarse names CPA clients expect: `image/*`, `audio/*`, and `video/*` entries become `image`, `audio`, and `video`, coarse tokens are kept unchanged, and duplicates are removed. MIME types without a coarse counterpart are dropped when a coarse modality is present. If none is present, the unknown entries are preserved (deduplicated) so a declared list never becomes undeclared. Vision-capable models now advertise `image` input instead of appearing text-only.

## Upgrade Notes

- Replace the old plugin binary with the new release binary.
- Restart CLIProxyAPI after replacing the plugin.

**Full Changelog**: https://github.com/massiveits/opencode-go-cliproxyapi/compare/v0.2.4...v0.2.5
