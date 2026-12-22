// Package responses implements the OpenAI Responses protocol adapter
// (arch §8): upstream endpoint /v1/responses serving GPT 5.6 Luna and
// any catalog model declared compatible (FR-004). Request translation is
// FR-005, response and stream translation FR-006, acceptance coverage
// AC §D. Responses support is REQUIRED first-release scope, not
// experimental (07-open-questions.md §5).
//
// Per arch §8 this package is isolated from the scheduler and catalog
// manager and uses only stdlib JSON primitives.
package responses

import (
	"encoding/json"
	"fmt"
	"slices"
	"strings"

	"github.com/router-for-me/CLIProxyAPI/v8/sdk/pluginapi"

	"opencode-go-cliproxyapi/internal/adapter/shared"
	"opencode-go-cliproxyapi/internal/catalog"
	"opencode-go-cliproxyapi/internal/errclass"
	"opencode-go-cliproxyapi/internal/thinking"
)

// EndpointPath is the upstream endpoint path for the Responses route (FR-004).
var EndpointPath = catalog.RouteResponses.EndpointPath()

// BuildRequest translates an inbound request body from sourceFormat
// ("openai" Chat Completions, "claude" Anthropic Messages,
// "openai-response" native Responses passthrough) into a Responses body
// for upstreamModel (FR-005, AC §D). upstreamModel replaces whatever
// client-facing model ID the request carried (FR-003). ts is the target
// model's declared reasoning capability and drives budget→effort mapping
// via the shared thinking package; nil falls back to the default ladder.
// Unknown formats are ClassUnsupported; malformed input is
// ClassTranslation; messages are descriptive and redacted.
func BuildRequest(upstreamModel string, sourceFormat string, sourceBody []byte, ts *pluginapi.ThinkingSupport, tools ...*shared.ResponseTools) ([]byte, *errclass.Error) {
	switch sourceFormat {
	case "openai-response":
		if !strings.HasPrefix(strings.ToLower(upstreamModel), "gpt") {
			return fromResponsesNormalized(upstreamModel, sourceBody, tools...)
		}
		return shared.RewriteModelID(upstreamModel, sourceBody, "openai-response")
	case "openai":
		return fromChatCompletions(upstreamModel, sourceBody, ts)
	case "claude":
		return fromClaudeMessages(upstreamModel, sourceBody, ts)
	default:
		return nil, shared.UnsupportedFormat(sourceFormat, EndpointPath)
	}
}

// fromResponsesNormalized normalizes a native Responses passthrough body
// for non-GPT upstream models: merges additional_tools input items into
// tools, unrolls namespace tools, rewrites custom tools to functions, and
// strips search_content_types from web_search tools (the OpenCode Go
// native Responses server only allows it on web_search_preview). Unknown
// top-level fields pass through via the raw map.
func fromResponsesNormalized(upstreamModel string, sourceBody []byte, tools ...*shared.ResponseTools) ([]byte, *errclass.Error) {
	var src shared.ResponsesRequest
	if err := json.Unmarshal(sourceBody, &src); err != nil {
		return nil, errclass.Translation("invalid Responses request body: malformed JSON")
	}

	var raw map[string]json.RawMessage
	if err := json.Unmarshal(sourceBody, &raw); err != nil {
		return nil, errclass.Translation("invalid Responses request body: malformed JSON")
	}
	if raw == nil {
		return nil, errclass.Translation("invalid Responses request body: malformed JSON")
	}

	// Verbatim raw input preservation: decode input as raw messages so
	// unmodeled fields (web_search_call action/status, reasoning
	// summary/encrypted_content) survive byte-for-byte.
	preserved := make([]json.RawMessage, 0)
	inputTouched := false
	if inputRaw, ok := raw["input"]; ok && len(inputRaw) > 0 && string(inputRaw) != "null" {
		var items []json.RawMessage
		if err := json.Unmarshal(inputRaw, &items); err == nil {
			inputTouched = true
			for _, item := range items {
				var meta struct {
					Type string `json:"type"`
				}
				_ = json.Unmarshal(item, &meta)
				switch meta.Type {
				case "additional_tools":
					var at struct {
						Tools []shared.RespTool `json:"tools"`
					}
					if err := json.Unmarshal(item, &at); err != nil {
						return nil, errclass.Translation("additional_tools requires a tools array")
					}
					if at.Tools == nil {
						return nil, errclass.Translation("additional_tools requires a tools array")
					}
					src.Tools = append(src.Tools, at.Tools...)
				case "custom_tool_call":
					var m map[string]json.RawMessage
					if err := json.Unmarshal(item, &m); err != nil {
						return nil, errclass.Translation("invalid Responses request body: malformed JSON")
					}
					typeBytes, _ := json.Marshal("function_call")
					m["type"] = typeBytes
					if inRaw, ok := m["input"]; ok {
						var s string
						var argsStr string
						if json.Unmarshal(inRaw, &s) == nil {
							b, _ := json.Marshal(map[string]string{"input": s})
							argsStr = string(b)
						} else {
							b, _ := json.Marshal(map[string]json.RawMessage{"input": inRaw})
							argsStr = string(b)
						}
						ab, _ := json.Marshal(argsStr)
						m["arguments"] = ab
						delete(m, "input")
					}
					b, err := json.Marshal(m)
					if err != nil {
						return nil, errclass.Translation("failed to encode normalized Responses request: " + err.Error())
					}
					preserved = append(preserved, b)
				case "custom_tool_call_output":
					var m map[string]json.RawMessage
					if err := json.Unmarshal(item, &m); err != nil {
						return nil, errclass.Translation("invalid Responses request body: malformed JSON")
					}
					typeBytes, _ := json.Marshal("function_call_output")
					m["type"] = typeBytes
					b, err := json.Marshal(m)
					if err != nil {
						return nil, errclass.Translation("failed to encode normalized Responses request: " + err.Error())
					}
					preserved = append(preserved, b)
				case "compaction", "reasoning":
					// Dropped: non-GPT upstreams reject historical reasoning and compaction blobs.
				case "function_call":
					var m map[string]json.RawMessage
					if err := json.Unmarshal(item, &m); err != nil {
						return nil, errclass.Translation("invalid Responses request body: malformed JSON")
					}
					var args string
					if rawArgs, ok := m["arguments"]; ok {
						_ = json.Unmarshal(rawArgs, &args)
					}
					ab, _ := json.Marshal(shared.DefaultArgs(args))
					m["arguments"] = ab
					b, err := json.Marshal(m)
					if err != nil {
						return nil, errclass.Translation("failed to encode normalized Responses request: " + err.Error())
					}
					preserved = append(preserved, b)
				default:
					preserved = append(preserved, item)
				}
			}
		} else {
			var s string
			if json.Unmarshal(inputRaw, &s) != nil {
				return nil, errclass.Translation("input must be a string or an array of items")
			}
		}
	}

	rt := shared.ResponseToolContext(tools)
	toolReq := &shared.ResponsesRequest{Tools: src.Tools, ToolChoice: src.ToolChoice}
	if _, eErr := rt.Normalize(toolReq, EndpointPath); eErr != nil {
		return nil, eErr
	}
	src.Tools = toolReq.Tools
	src.ToolChoice = toolReq.ToolChoice

	modelBytes, _ := json.Marshal(upstreamModel)
	raw["model"] = modelBytes

	toolsClean := make([]any, len(src.Tools))
	for i, t := range src.Tools {
		if t.Type == "web_search" {
			toolsClean[i] = map[string]any{"type": "web_search"}
		} else {
			toolsClean[i] = t
		}
	}
	toolsBytes, _ := json.Marshal(toolsClean)
	raw["tools"] = toolsBytes

	if inputTouched {
		inputBytes, _ := json.Marshal(preserved)
		raw["input"] = inputBytes
	}

	if len(src.ToolChoice) > 0 {
		raw["tool_choice"] = src.ToolChoice
	}

	out, err := json.Marshal(raw)
	if err != nil {
		return nil, errclass.Translation("failed to encode normalized Responses request: " + err.Error())
	}
	return out, nil
}

// ---- target wire shape -------------------------------------------------

type responsesEnvelope struct {
	Model             string            `json:"model"`
	Input             []any             `json:"input,omitempty"`
	Instructions      string            `json:"instructions,omitempty"`
	Tools             []shared.RespTool `json:"tools,omitempty"`
	ToolChoice        json.RawMessage   `json:"tool_choice,omitempty"`
	ParallelToolCalls *bool             `json:"parallel_tool_calls,omitempty"`
	Reasoning         map[string]any    `json:"reasoning,omitempty"`
	MaxOutputTokens   *int64            `json:"max_output_tokens,omitempty"`
	Stream            bool              `json:"stream,omitempty"`
	Temperature       *float64          `json:"temperature,omitempty"`
	TopP              *float64          `json:"top_p,omitempty"`
}

func msgItem(role string, parts []map[string]any) map[string]any {
	return map[string]any{"type": "message", "role": role, "content": parts}
}

// textPart renders message text; assistant history replays with
// output_text, every other role uses input_text.
func textPart(role, text string) map[string]any {
	if role == "assistant" {
		return map[string]any{"type": "output_text", "text": text}
	}
	return map[string]any{"type": "input_text", "text": text}
}

func imagePart(url string) map[string]any {
	return map[string]any{"type": "input_image", "image_url": url}
}

// respToolChoice renders a shared.DecodeToolChoice kind into the Responses
// wire value; absent yields nil so omitempty drops the field. It is
// infallible: shared.DecodeToolChoice emits exactly the closed set below,
// so the switch covers every possible kind (the exhaustiveness test in
// request_test.go enforces this against shared.AllToolChoiceKinds).
func respToolChoice(kind, name string) json.RawMessage {
	switch kind {
	case shared.ToolChoiceAuto:
		return json.RawMessage(`"auto"`)
	case shared.ToolChoiceAny:
		return json.RawMessage(`"required"`)
	case shared.ToolChoiceNone:
		return json.RawMessage(`"none"`)
	case shared.ToolChoiceNamed:
		b, _ := json.Marshal(map[string]any{"type": "function", "name": name})
		return b
	}
	return nil
}

// ---- Chat Completions source -------------------------------------------

// contentParts normalizes an OpenAI-style content field (JSON string or
// typed parts) into Responses input parts for the given role (FR-005
// multimodal preservation). The shared kernel owns validation and the
// empty-input policy: empty-text parts decode to zero parts so empty
// messages drop identically on every route (F5 parity).
func contentParts(raw json.RawMessage, role string) ([]map[string]any, *errclass.Error) {
	parts, eErr := shared.DecodeStringOrParts(raw, EndpointPath)
	if eErr != nil {
		return nil, eErr
	}
	out := make([]map[string]any, 0, len(parts))
	for _, p := range parts {
		if p.ImageURL != "" {
			out = append(out, imagePart(p.ImageURL))
			continue
		}
		out = append(out, textPart(role, p.Text))
	}
	return out, nil
}

// fromChatCompletions translates a Chat Completions request into a
// Responses request (FR-005, AC §D): system/developer messages become
// instructions, user/assistant turns become message items (assistant
// replaying output_text), tool_calls history becomes function_call items,
// tool results become function_call_output items, max_tokens/
// max_completion_tokens become max_output_tokens, and reasoning_effort goes
// through reasoningEffortFor (auto, undeclared none, and no-reasoning models
// omit the field).
// tool_choice is decoded by the shared classifier and rendered into the
// Responses wire values ("auto"/"none"/"required", flat
// {type:function,name} for a forced tool); parallel_tool_calls passes
// through as-is.
//
// Explicit omission policy (FR-005 "where compatible"): `stop` has no
// Responses equivalent and is dropped, as are sampling/extras without an
// equivalent (logprobs, frequency_penalty, presence_penalty, n, seed,
// response_format, logit_bias) via struct selection. Tool calls are never
// dropped silently.
func fromChatCompletions(upstreamModel string, body []byte, ts *pluginapi.ThinkingSupport) ([]byte, *errclass.Error) {
	var src shared.ChatCompletionsRequest
	if err := json.Unmarshal(body, &src); err != nil {
		return nil, errclass.Translation("malformed openai request JSON: " + err.Error())
	}
	req := &responsesEnvelope{
		Model:             upstreamModel,
		Stream:            src.Stream,
		Temperature:       src.Temperature,
		TopP:              src.TopP,
		ParallelToolCalls: src.ParallelToolCalls,
	}
	kind, tcName, eErr := shared.DecodeToolChoice(src.ToolChoice)
	if eErr != nil {
		return nil, eErr
	}
	req.ToolChoice = respToolChoice(kind, tcName)
	if src.MaxTokens != nil && *src.MaxTokens > 0 {
		req.MaxOutputTokens = src.MaxTokens
	} else if src.MaxCompletionTokens != nil && *src.MaxCompletionTokens > 0 {
		req.MaxOutputTokens = src.MaxCompletionTokens
	}
	if src.ReasoningEffort != "" {
		if effort, ok := reasoningEffortFor(strings.ToLower(strings.TrimSpace(src.ReasoningEffort)), ts); ok {
			req.Reasoning = map[string]any{"effort": effort}
		}
	}

	var instr strings.Builder
	for i := range src.Messages {
		m := &src.Messages[i]
		switch m.Role {
		case "system", "developer":
			parts, eErr := contentParts(m.Content, m.Role)
			if eErr != nil {
				return nil, eErr
			}
			// Instructions have no image representation: reject like the
			// sibling routes instead of dropping silently (FR-005).
			for _, p := range parts {
				if typ, _ := p["type"].(string); typ != "input_text" && typ != "output_text" {
					return nil, shared.SystemImageRejected()
				}
			}
			if text := shared.JoinTexts(parts); text != "" {
				if instr.Len() > 0 {
					instr.WriteString("\n\n")
				}
				instr.WriteString(text)
			}
		case "user":
			parts, eErr := contentParts(m.Content, m.Role)
			if eErr != nil {
				return nil, eErr
			}
			if len(parts) > 0 {
				req.Input = append(req.Input, msgItem(m.Role, parts))
			}
		case "assistant":
			parts, eErr := contentParts(m.Content, m.Role)
			if eErr != nil {
				return nil, eErr
			}
			if len(parts) > 0 {
				req.Input = append(req.Input, msgItem(m.Role, parts))
			}
			for _, tc := range m.ToolCalls {
				req.Input = append(req.Input, map[string]any{
					"type":      "function_call",
					"call_id":   tc.ID,
					"name":      tc.Function.Name,
					"arguments": shared.DefaultArgs(tc.Function.Arguments),
				})
			}
		case "tool":
			parts, eErr := contentParts(m.Content, m.Role)
			if eErr != nil {
				return nil, eErr
			}
			for _, p := range parts {
				if typ, _ := p["type"].(string); typ != "input_text" && typ != "output_text" {
					return nil, errclass.Translation(fmt.Sprintf(
						"unsupported tool content part type %q; function_call_output carries text only", typ))
				}
			}
			req.Input = append(req.Input, map[string]any{
				"type":    "function_call_output",
				"call_id": m.ToolCallID,
				"output":  shared.JoinTexts(parts),
			})
		default:
			return nil, shared.ValidateRole(m.Role, EndpointPath)
		}
	}
	req.Instructions = instr.String()

	for _, t := range src.Tools {
		if eErr := shared.FunctionTool(t.Type, EndpointPath); eErr != nil {
			return nil, eErr
		}
		req.Tools = append(req.Tools, shared.RespTool{
			Type:        "function",
			Name:        t.Function.Name,
			Description: t.Function.Description,
			Parameters:  shared.ObjectSchema(t.Function.Parameters),
		})
	}
	b, _ := json.Marshal(req) // only marshallable composed types; cannot fail
	return b, nil
}

// ---- Claude Messages source --------------------------------------------

// reasoningEffortFor is the Responses off-state and capability policy
// (FR-005) applied to already-resolved efforts from the Chat-source leg and
// from budget-derived Claude thinking. Explicit Claude output_config.effort
// forwarding bypasses this policy. The dynamic "auto" sentinel has no wire
// representation here, so the reasoning field is omitted entirely (no dynamic
// sentinel on the Responses wire). "none" forwards verbatim when the model
// declares it via SupportedLevels; when "none" is not declared there is
// nothing to express, so the field is omitted rather than clamped to the
// weakest representable level. A model with no reasoning capability omits the
// field; every other level forwards as-is.
func reasoningEffortFor(effort string, ts *pluginapi.ThinkingSupport) (string, bool) {
	switch {
	case effort == "", effort == "auto":
		return "", false
	case effort == "none":
		if slices.Contains(thinking.SupportedLevels(ts), "none") {
			return effort, true
		}
		return "", false
	default:
		if !thinking.HasReasoningCapability(ts) {
			return "", false
		}
		return effort, true
	}
}

// fromClaudeMessages translates an Anthropic Messages request into a
// Responses request (FR-005, AC §D): system becomes instructions, text/
// image blocks become input parts, tool_use/tool_result become
// function_call/function_call_output items, an enabled thinking budget
// maps to reasoning.effort through reasoningEffortFor (the "auto" sentinel
// and an undeclared "none" omit the field entirely; a declared "none"
// forwards), max_tokens becomes max_output_tokens (defaulted by the
// shared kernel, FR-005). Decoding is owned entirely by the shared
// Claude-request kernel; only target-shape rendering stays local.
//
// Explicit omission policy (FR-005 "where compatible"): stop_sequences is
// dropped (no Responses equivalent); thinking/redacted_thinking blocks are
// dropped because signed Anthropic chain-of-thought has no Responses input
// representation (the thinking *control* maps to reasoning.effort); images
// nested inside tool_result content are rejected descriptively, never
// silently lost (FR-005). The tool_result is_error flag has no Responses
// field and is preserved as an "[error] " marker in the output text rather
// than lost silently.
func fromClaudeMessages(upstreamModel string, body []byte, ts *pluginapi.ThinkingSupport) ([]byte, *errclass.Error) {
	src, eErr := shared.DecodeClaudeMessages(body)
	if eErr != nil {
		return nil, eErr
	}
	req := &responsesEnvelope{
		Model:           upstreamModel,
		MaxOutputTokens: &src.MaxTokens,
		Stream:          src.Stream,
		Temperature:     src.Temperature,
		TopP:            src.TopP,
	}
	req.ToolChoice = respToolChoice(src.ToolChoiceKind, src.ToolChoiceName)
	if effort := src.OutputConfig.NormalizedEffort(); effort != "" {
		// Explicit effort wins over a budget-derived level and follows the
		// Chat-source leg: forwarded as-is except the "auto" sentinel.
		if effort != "auto" {
			req.Reasoning = map[string]any{"effort": effort}
		}
	} else if shared.ThinkingEnabled(src.Thinking) {
		if effort, ok := reasoningEffortFor(thinking.EffortFromBudget(src.Thinking.BudgetTokens, ts), ts); ok {
			req.Reasoning = map[string]any{"effort": effort}
		}
	}
	req.Instructions = src.System

	for _, m := range src.Messages {
		if m.Role == "system" {
			text := m.Content
			for _, blk := range m.Blocks {
				switch blk.Kind {
				case "text":
					if text != "" {
						text += "\n\n"
					}
					text += blk.Text
				case "image":
					return nil, shared.SystemImageRejected()
				case "thinking", "redacted_thinking":
					// omitted per the FR-005 policy in the doc comment
				default:
					return nil, shared.UnsupportedPartType(blk.Kind, EndpointPath)
				}
			}
			if text != "" {
				if req.Instructions != "" {
					req.Instructions += "\n\n"
				}
				req.Instructions += text
			}
			continue
		}
		switch m.Role {
		case "user", "assistant":
		default:
			return nil, shared.ValidateRole(m.Role, EndpointPath)
		}
		var parts []map[string]any
		flush := func() {
			if len(parts) > 0 {
				req.Input = append(req.Input, msgItem(m.Role, parts))
				parts = nil
			}
		}
		if m.Content != "" {
			parts = append(parts, textPart(m.Role, m.Content))
		}
		for _, blk := range m.Blocks {
			switch blk.Kind {
			case "text":
				parts = append(parts, textPart(m.Role, blk.Text))
			case "image":
				parts = append(parts, imagePart(blk.URL))
			case "tool_use":
				flush()
				args := shared.DefaultArgs(string(blk.Input))
				req.Input = append(req.Input, map[string]any{
					"type":      "function_call",
					"call_id":   blk.CallID,
					"name":      blk.Name,
					"arguments": args,
				})
			case "tool_result":
				flush()
				output, eErr := shared.ToolResultText(blk.Result, "function_call_output carries text only")
				if eErr != nil {
					return nil, eErr
				}
				if blk.IsError {
					output = shared.ToolResultErrorPrefix + output
				}
				req.Input = append(req.Input, map[string]any{
					"type":    "function_call_output",
					"call_id": blk.CallID,
					"output":  output,
				})
			case "thinking", "redacted_thinking":
				// omitted per the FR-005 policy in the doc comment
			default:
				flush()
				return nil, shared.UnsupportedPartType(blk.Kind, EndpointPath)
			}
		}
		flush()
	}

	for _, t := range src.Tools {
		// Claude tools carry no type field (validation cannot reject here).
		req.Tools = append(req.Tools, shared.RespTool{
			Type:        "function",
			Name:        t.Name,
			Description: t.Description,
			Parameters:  shared.ObjectSchema(t.InputSchema),
		})
	}
	b, _ := json.Marshal(req) // only marshallable composed types; cannot fail
	return b, nil
}
