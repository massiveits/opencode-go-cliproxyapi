package catalog

import (
	"context"
	"reflect"
	"strings"
	"testing"

	"github.com/router-for-me/CLIProxyAPI/v8/sdk/pluginapi"
)

// nativeCatalog is a sanitized sample of the current OpenCode Go /models
// shape: nested limit/modalities/capabilities objects, legacy fallbacks, and
// metadata the plugin does not act on (cost, provider api fields).
const nativeCatalog = `{"data":[
{"id":"glm-5.3","name":"GLM-5.3","recommended_api":"chat-completions","limit":{"context":204800,"output":131072},
 "modalities":{"input":["text","image"],"output":["text"]},
 "capabilities":{"reasoning":{"supported":true,"effort":["low","medium","high"],"toggle":true},"tool_call":true},
 "cost":{"input":1,"output":3},"api":{"url":"https://example.invalid/v1","npm":"@ai-sdk/openai-compatible"}},
{"id":"kimi-k3","recommended_api":"chat-completions","context_length":131072,"max_output_tokens":8192,"input_modes":["text"],"output_modes":["text"],
 "thinking":{"levels":["low","high"],"max":4096}},
{"id":"qwen3.7-max","recommended_api":"messages","limit":{"context":262144,"output":65536},"context_length":1,"max_output_tokens":2,
 "modalities":{"input":["text"]},"input_modes":["audio"],"output_modalities":["text"],
 "capabilities":{"reasoning":{"supported":true,"effort":["max","high","HIGH"," low ","bogus"],"budget":{"max":262144}}},
 "thinking":{"levels":["low"],"zero_allowed":true,"max":512}},
{"id":"deepseek-v4","recommended_api":"chat-completions","limit":{"context":-5,"output":1.5},"context_length":64000,"max_output_tokens":4096,
 "capabilities":{"reasoning":{"supported":true,"effort":["none","high"],"budget":{}}}},
{"id":"minimax-m3","recommended_api":"messages","limit":"oops","modalities":{"input":[1]},"context_length":1000,"input_modalities":["text"],
 "capabilities":{"reasoning":{"supported":true}}},
{"id":"glm-5.3-unsupported","recommended_api":"chat-completions",
 "capabilities":{"reasoning":{"supported":false,"effort":["high"],"toggle":true,"budget":{"max":4096}}}},
{"id":"toggle-model","recommended_api":"chat-completions","capabilities":{"reasoning":{"supported":true,"toggle":true}}},
{"id":"budget-model","recommended_api":"chat-completions","capabilities":{"reasoning":{"supported":true,"budget":{"max":32768}}}},
{"id":"malformed-reasoning","recommended_api":"chat-completions",
 "capabilities":{"reasoning":{"supported":true,"effort":"high"}},"thinking":{"levels":["medium"],"max":2048}},
{"id":"malformed-capabilities","recommended_api":"chat-completions","capabilities":"oops","thinking":{"levels":["high"]}},
{"id":"obsolete-bool","recommended_api":"chat-completions","capabilities":{"reasoning":true},"thinking":{"levels":["medium"],"max":2048}},
{"id":"capability-no-reasoning","recommended_api":"chat-completions","capabilities":{"tool_call":true},"thinking":{"levels":["low","high"]}},
{"id":"unsupported-precedence","recommended_api":"chat-completions","capabilities":{"reasoning":{"supported":false}},"thinking":{"levels":["high"],"max":4096}},
{"id":"invalid-budget-max","recommended_api":"chat-completions","capabilities":{"reasoning":{"supported":true,"effort":["low","high"],"budget":{"max":"big"}}}},
{"id":"malformed-budget","recommended_api":"chat-completions","capabilities":{"reasoning":{"supported":true,"toggle":true,"budget":"oops"}}}
]}`

func nativeManager(t *testing.T, body string) *Manager {
	t.Helper()
	fc := &fakeClient{resp: pluginapi.HTTPResponse{StatusCode: 200, Body: []byte(body)}}
	m := newManager(testCfg(), fc)
	mustRefresh(t, m)
	return m
}

func TestNativeNestedMetadata(t *testing.T) {
	m := nativeManager(t, nativeCatalog)
	models := m.Models()
	if len(models) != 15 {
		t.Fatalf("every entry must stay routable, got %d: %+v (unsupported %+v)", len(models), models, m.Unsupported())
	}
	for _, tc := range []struct {
		id                   string
		context, output      int64
		inputModes, outModes []string
		thinking             *pluginapi.ThinkingSupport
	}{
		// Current native shape: effort list plus toggle.
		{"glm-5.3", 204800, 131072, []string{"text", "image"}, []string{"text"},
			&pluginapi.ThinkingSupport{Levels: []string{"low", "medium", "high"}, ZeroAllowed: true}},
		// Legacy flat fields and legacy top-level thinking remain supported.
		{"kimi-k3", 131072, 8192, []string{"text"}, []string{"text"},
			&pluginapi.ThinkingSupport{Levels: []string{"low", "high"}, Max: 4096}},
		// Valid nested values win over flat/legacy ones; effort canonicalizes
		// and budget.max maps to Max.
		{"qwen3.7-max", 262144, 65536, []string{"text"}, []string{"text"},
			&pluginapi.ThinkingSupport{Levels: []string{"low", "high", "max"}, Max: 262144}},
		// Non-positive or fractional nested limits fall back to flat; an
		// explicit "none" effort sets ZeroAllowed and stays in Levels.
		{"deepseek-v4", 64000, 4096, nil, nil,
			&pluginapi.ThinkingSupport{Levels: []string{"none", "high"}, ZeroAllowed: true}},
		// Malformed nested objects are ignored, not fatal; supported:true
		// with no controls is a non-nil empty capability.
		{"minimax-m3", 1000, 0, []string{"text"}, nil,
			&pluginapi.ThinkingSupport{}},
		// supported:false maps to a non-nil empty capability, ignoring other fields.
		{"glm-5.3-unsupported", 0, 0, nil, nil,
			&pluginapi.ThinkingSupport{}},
		// Toggle only sets ZeroAllowed without synthesizing "none" into Levels.
		{"toggle-model", 0, 0, nil, nil,
			&pluginapi.ThinkingSupport{ZeroAllowed: true}},
		// budget.max alone sets Max.
		{"budget-model", 0, 0, nil, nil,
			&pluginapi.ThinkingSupport{Max: 32768}},
		// Invalid budget.max is diagnosed and ignored without discarding
		// supported, effort, or toggle metadata.
		{"invalid-budget-max", 0, 0, nil, nil,
			&pluginapi.ThinkingSupport{Levels: []string{"low", "high"}}},
		{"malformed-budget", 0, 0, nil, nil,
			&pluginapi.ThinkingSupport{ZeroAllowed: true}},
		// Malformed native reasoning falls back to legacy thinking.
		{"malformed-reasoning", 0, 0, nil, nil,
			&pluginapi.ThinkingSupport{Levels: []string{"medium"}, Max: 2048}},
		// Malformed capabilities envelope falls back to legacy thinking.
		{"malformed-capabilities", 0, 0, nil, nil,
			&pluginapi.ThinkingSupport{Levels: []string{"high"}}},
		// Obsolete boolean native reasoning warns and falls back to legacy
		// thinking.
		{"obsolete-bool", 0, 0, nil, nil,
			&pluginapi.ThinkingSupport{Levels: []string{"medium"}, Max: 2048}},
		// A native capabilities object without a reasoning key falls back to
		// legacy thinking.
		{"capability-no-reasoning", 0, 0, nil, nil,
			&pluginapi.ThinkingSupport{Levels: []string{"low", "high"}}},
		// A native supported:false object takes precedence over legacy thinking.
		{"unsupported-precedence", 0, 0, nil, nil,
			&pluginapi.ThinkingSupport{}},
	} {
		got := findModel(t, models, tc.id)
		if got.ContextLimit != tc.context || got.OutputLimit != tc.output ||
			!reflect.DeepEqual(got.InputModes, tc.inputModes) || !reflect.DeepEqual(got.OutputModes, tc.outModes) {
			t.Errorf("%s: got context=%d output=%d in=%v out=%v", tc.id, got.ContextLimit, got.OutputLimit, got.InputModes, got.OutputModes)
		}
		if !reflect.DeepEqual(got.Thinking, tc.thinking) {
			t.Errorf("%s: thinking = %+v, want %+v", tc.id, got.Thinking, tc.thinking)
		}
	}

	glm := findModel(t, models, "glm-5.3")
	if glm.EndpointPath != "/v1/chat/completions" || glm.Protocol != RouteChatCompletions {
		t.Errorf("native api metadata must not affect routing: %+v", glm)
	}

	warns := strings.Join(m.Warnings(), "\n")
	for _, want := range []string{
		`model "deepseek-v4": ignoring invalid limit.context`,
		`model "deepseek-v4": ignoring invalid limit.output`,
		`model "minimax-m3": ignoring malformed limit metadata`,
		`model "minimax-m3": ignoring malformed modalities metadata`,
		`model "malformed-reasoning": ignoring malformed capabilities.reasoning metadata`,
		`model "malformed-capabilities": ignoring malformed capabilities metadata`,
		`model "obsolete-bool": ignoring malformed capabilities.reasoning metadata`,
		`model "invalid-budget-max": ignoring invalid capabilities.reasoning.budget.max`,
		`model "malformed-budget": ignoring malformed capabilities.reasoning.budget metadata`,
	} {
		if !strings.Contains(warns, want) {
			t.Errorf("missing diagnostic %q in:\n%s", want, warns)
		}
	}
	for _, id := range []string{"glm-5.3", "kimi-k3", "qwen3.7-max", "glm-5.3-unsupported", "toggle-model", "budget-model", "capability-no-reasoning", "unsupported-precedence"} {
		if strings.Contains(warns, `model "`+id+`":`) {
			t.Errorf("valid entry %s must not warn:\n%s", id, warns)
		}
	}
	for _, id := range []string{"deepseek-v4", "minimax-m3"} {
		if strings.Contains(warns, `model "`+id+`": ignoring malformed capabilities`) {
			t.Errorf("valid capabilities entry %s must not warn:\n%s", id, warns)
		}
	}
}

func TestNativeMetadataSurvivesSeedAndStaleRefresh(t *testing.T) {
	fc := &fakeClient{resp: pluginapi.HTTPResponse{StatusCode: 200, Body: []byte(nativeCatalog)}}
	m := newManager(testCfg(), fc)
	mustRefresh(t, m)

	seeded := newManager(testCfg(), fc)
	seeded.SeedFrom(m)
	if got := findModel(t, seeded.Models(), "glm-5.3"); got.ContextLimit != 204800 || len(got.InputModes) != 2 ||
		!reflect.DeepEqual(got.Thinking, &pluginapi.ThinkingSupport{Levels: []string{"low", "medium", "high"}, ZeroAllowed: true}) {
		t.Fatalf("seeded snapshot lost native metadata: %+v", got)
	}

	fc.set(pluginapi.HTTPResponse{StatusCode: 503}, nil)
	if err := m.Refresh(context.Background(), testKey); err == nil {
		t.Fatal("expected refresh failure")
	}
	if got := findModel(t, m.Models(), "qwen3.7-max"); got.OutputLimit != 65536 ||
		!reflect.DeepEqual(got.Thinking, &pluginapi.ThinkingSupport{Levels: []string{"low", "high", "max"}, Max: 262144}) {
		t.Fatalf("stale snapshot lost native metadata: %+v", got)
	}
}
