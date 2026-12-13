package catalog

import (
	"strings"
	"testing"

	"github.com/router-for-me/CLIProxyAPI/v8/sdk/pluginapi"

	"opencode-go-cliproxyapi/internal/config"
)

// TestRecommendedAPIRouting pins ticket 169: when the upstream catalog
// record publishes recommended_api, that value decides the route ahead of
// the family prefix table.
func TestRecommendedAPIRouting(t *testing.T) {
	body := `{"data":[
		{"id":"muse-ember-1.1-free","recommended_api":"responses"},
		{"id":"beam-contributor","recommended_api":"chat-completions"},
		{"id":"subq-savant-1.4-free","recommended_api":"responses"},
		{"id":"minimax-m4","recommended_api":"chat-completions"},
		{"id":"brand-new-family-1","recommended_api":"messages"}
	]}`
	fc := &fakeClient{resp: pluginapi.HTTPResponse{StatusCode: 200, Body: []byte(body)}}
	m := newManager(testCfg(), fc)
	mustRefresh(t, m)

	want := map[string]Route{
		"muse-ember-1.1-free":   RouteResponses,
		"beam-contributor":      RouteChatCompletions,
		"subq-savant-1.4-free":  RouteResponses,
		"minimax-m4":            RouteChatCompletions,
		"brand-new-family-1":    RouteMessages,
	}
	if len(m.Models()) != len(want) {
		t.Fatalf("routable = %+v, want %d models", m.Models(), len(want))
	}
	for id, route := range want {
		rec := findModel(t, m.Models(), id)
		if rec.Protocol != route {
			t.Errorf("%s: Protocol = %q, want %q (recommended_api)", id, rec.Protocol, route)
		}
		if rec.EndpointPath != route.EndpointPath() {
			t.Errorf("%s: EndpointPath = %q, want %q", id, rec.EndpointPath, route.EndpointPath())
		}
		if rec.PublicID != "opencode-go/"+id {
			t.Errorf("%s: PublicID = %q, want prefixed", id, rec.PublicID)
		}
	}
	if len(m.Unsupported()) != 0 {
		t.Errorf("unsupported = %+v, want none", m.Unsupported())
	}
}

// TestRecommendedAPIAbsentFallsBackToPrefix pins that a record without
// recommended_api keeps the existing family-prefix behaviour, including
// the no-route exclusion for unknown families.
func TestRecommendedAPIAbsentFallsBackToPrefix(t *testing.T) {
	body := `{"data":[
		{"id":"glm-5.2"},
		{"id":"minimax-m3"},
		{"id":"mystery-model"},
		{"id":"muse-ember-1.1-free"}
	]}`
	fc := &fakeClient{resp: pluginapi.HTTPResponse{StatusCode: 200, Body: []byte(body)}}
	m := newManager(testCfg(), fc)
	mustRefresh(t, m)

	if got := findModel(t, m.Models(), "glm-5.2").Protocol; got != RouteChatCompletions {
		t.Errorf("glm-5.2 fallback = %q, want chat-completions", got)
	}
	if got := findModel(t, m.Models(), "minimax-m3").Protocol; got != RouteMessages {
		t.Errorf("minimax-m3 fallback = %q, want messages", got)
	}
	unsup := m.Unsupported()
	if len(unsup) != 2 {
		t.Fatalf("unsupported = %+v, want mystery-model and muse-ember-1.1-free", unsup)
	}
	for _, u := range unsup {
		if u.Reason != "no route determined" {
			t.Errorf("%s: Reason = %q, want %q", u.UpstreamID, u.Reason, "no route determined")
		}
	}
}

// TestRecommendedAPIUnsupportedExcluded pins that a present but
// unsupported recommended_api excludes the model with a reason naming
// the value, and never falls through to the family prefix table (both
// gpt-6-luna-decision and qwen3-embedding-8b have prefixes that would
// otherwise route them).
func TestRecommendedAPIUnsupportedExcluded(t *testing.T) {
	body := `{"data":[
		{"id":"gpt-6-luna-decision","recommended_api":"systemone"},
		{"id":"qwen3-embedding-8b","recommended_api":"embeddings"},
		{"id":"gemini-4-argon","recommended_api":"interactions"},
		{"id":"glm-5.2","recommended_api":"chat-completions"}
	]}`
	fc := &fakeClient{resp: pluginapi.HTTPResponse{StatusCode: 200, Body: []byte(body)}}
	m := newManager(testCfg(), fc)
	mustRefresh(t, m)

	if len(m.Models()) != 1 || m.Models()[0].UpstreamID != "glm-5.2" {
		t.Fatalf("routable = %+v, want only glm-5.2", m.Models())
	}
	wantReasons := map[string]string{
		"gpt-6-luna-decision": "systemone",
		"qwen3-embedding-8b":  "embeddings",
		"gemini-4-argon":      "interactions",
	}
	unsup := m.Unsupported()
	if len(unsup) != len(wantReasons) {
		t.Fatalf("unsupported = %+v, want %d entries", unsup, len(wantReasons))
	}
	for _, u := range unsup {
		want, ok := wantReasons[u.UpstreamID]
		if !ok {
			t.Errorf("unexpected unsupported entry %+v", u)
			continue
		}
		if !strings.Contains(u.Reason, "recommended_api") || !strings.Contains(u.Reason, want) {
			t.Errorf("%s: Reason = %q, want it to name recommended_api %q", u.UpstreamID, u.Reason, want)
		}
	}
}

// TestRouteOverrideBeatsRecommendedAPI pins the priority order: user
// route-overrides win over recommended_api, including over an
// unsupported recommended_api.
func TestRouteOverrideBeatsRecommendedAPI(t *testing.T) {
	cfg := testCfg()
	cfg.RouteOverrides = map[string]config.RouteOverride{
		"muse-ember-1.1-free": {Protocol: "messages", Endpoint: "/v1/messages"},
		"some-decision":       {Protocol: "responses", Endpoint: "/v1/responses"},
	}
	body := `{"data":[
		{"id":"muse-ember-1.1-free","recommended_api":"responses"},
		{"id":"some-decision","recommended_api":"systemone"}
	]}`
	fc := &fakeClient{resp: pluginapi.HTTPResponse{StatusCode: 200, Body: []byte(body)}}
	m := newManager(cfg, fc)
	mustRefresh(t, m)

	if got := findModel(t, m.Models(), "muse-ember-1.1-free").Protocol; got != RouteMessages {
		t.Errorf("override over recommended_api = %q, want messages", got)
	}
	if got := findModel(t, m.Models(), "some-decision").Protocol; got != RouteResponses {
		t.Errorf("override over unsupported recommended_api = %q, want responses", got)
	}
	if len(m.Unsupported()) != 0 {
		t.Errorf("unsupported = %+v, want none (overrides route both)", m.Unsupported())
	}
}
