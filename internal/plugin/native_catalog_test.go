package plugin

import (
	"reflect"
	"testing"

	"github.com/router-for-me/CLIProxyAPI/v8/sdk/pluginapi"
)

func TestRegisterPublishesNativeNestedMetadata(t *testing.T) {
	const body = `{"data":[` +
		`{"id":"glm-5.3","recommended_api":"chat-completions","limit":{"context":204800,"output":131072},` +
		`"modalities":{"input":["text","image"],"output":["text"]},` +
		`"capabilities":{"reasoning":{"supported":true,"effort":["low","medium","high"],"toggle":true,"budget":{"max":131072}}}},` +
		`{"id":"no-reasoning","recommended_api":"chat-completions",` +
		`"capabilities":{"reasoning":{"supported":false}}}]}`
	m, _ := newTestManager(catalogResponder(true, body))
	t.Cleanup(func() { _, _ = m.HandleCall("plugin.shutdown", nil) })
	if _, err := m.HandleCall("plugin.register", lifecycleRequestBody(testValidYAML)); err != nil {
		t.Fatalf("register: %v", err)
	}
	var static pluginapi.ModelResponse
	decodeResult(t, mustHandle(t, m, "model.static", nil), &static)
	if len(static.Models) != 2 {
		t.Fatalf("static = %+v", static)
	}
	var glm, noReasoning *pluginapi.ModelInfo
	for i := range static.Models {
		info := &static.Models[i]
		switch info.ID {
		case "opencode-go/glm-5.3":
			glm = info
		case "opencode-go/no-reasoning":
			noReasoning = info
		}
	}
	if glm == nil || noReasoning == nil {
		t.Fatalf("models = %+v", static.Models)
	}
	if glm.ContextLength != 204800 || glm.MaxCompletionTokens != 131072 ||
		!reflect.DeepEqual(glm.SupportedInputModalities, []string{"text", "image"}) ||
		!reflect.DeepEqual(glm.SupportedOutputModalities, []string{"text"}) {
		t.Fatalf("model info = %+v", glm)
	}
	if !reflect.DeepEqual(glm.Thinking, &pluginapi.ThinkingSupport{
		Levels: []string{"low", "medium", "high"}, ZeroAllowed: true, Max: 131072,
	}) {
		t.Fatalf("thinking = %+v", glm.Thinking)
	}
	if noReasoning.Thinking == nil || !reflect.DeepEqual(noReasoning.Thinking, &pluginapi.ThinkingSupport{}) {
		t.Fatalf("no-reasoning thinking = %+v, want non-nil empty", noReasoning.Thinking)
	}
}
