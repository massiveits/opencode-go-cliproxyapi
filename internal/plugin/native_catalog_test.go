package plugin

import (
	"reflect"
	"testing"

	"github.com/router-for-me/CLIProxyAPI/v8/sdk/pluginapi"
)

func TestRegisterPublishesNativeNestedMetadata(t *testing.T) {
	const body = `{"data":[{"id":"glm-5.3","recommended_api":"chat-completions","limit":{"context":204800,"output":131072},` +
		`"modalities":{"input":["text","image"],"output":["text"]},"capabilities":{"reasoning":true}}]}`
	m, _ := newTestManager(catalogResponder(true, body))
	t.Cleanup(func() { _, _ = m.HandleCall("plugin.shutdown", nil) })
	if _, err := m.HandleCall("plugin.register", lifecycleRequestBody(testValidYAML)); err != nil {
		t.Fatalf("register: %v", err)
	}
	var static pluginapi.ModelResponse
	decodeResult(t, mustHandle(t, m, "model.static", nil), &static)
	if len(static.Models) != 1 {
		t.Fatalf("static = %+v", static)
	}
	got := static.Models[0]
	if got.ID != "opencode-go/glm-5.3" || got.ContextLength != 204800 || got.MaxCompletionTokens != 131072 ||
		!reflect.DeepEqual(got.SupportedInputModalities, []string{"text", "image"}) ||
		!reflect.DeepEqual(got.SupportedOutputModalities, []string{"text"}) {
		t.Fatalf("model info = %+v", got)
	}
	if got.Thinking != nil {
		t.Fatalf("capabilities.reasoning must not synthesize thinking levels: %+v", got.Thinking)
	}
}

func TestRegisterNormalizesMIMEModalities(t *testing.T) {
	const body = `{"data":[{"id":"deepseek-v4.1-flash","recommended_api":"chat-completions",` +
		`"modalities":{"input":["text","image/jpeg","image/png","audio/mpeg","video/mp4","application/pdf","image"],` +
		`"output":["text","audio/mpeg"]}}]}`
	m, _ := newTestManager(catalogResponder(true, body))
	t.Cleanup(func() { _, _ = m.HandleCall("plugin.shutdown", nil) })
	if _, err := m.HandleCall("plugin.register", lifecycleRequestBody(testValidYAML)); err != nil {
		t.Fatalf("register: %v", err)
	}
	var static pluginapi.ModelResponse
	decodeResult(t, mustHandle(t, m, "model.static", nil), &static)
	if len(static.Models) != 1 {
		t.Fatalf("static = %+v", static)
	}
	got := static.Models[0]
	if !reflect.DeepEqual(got.SupportedInputModalities, []string{"text", "image", "audio", "video"}) {
		t.Errorf("input modalities = %v, want [text image audio video]", got.SupportedInputModalities)
	}
	if !reflect.DeepEqual(got.SupportedOutputModalities, []string{"text", "audio"}) {
		t.Errorf("output modalities = %v, want [text audio]", got.SupportedOutputModalities)
	}
}
