// Package catalog fetches the live OpenCode Go /v1/models catalog,
// normalizes metadata, assigns routes, and serves the last good snapshot
// (FR-002, FR-003, FR-004, FR-010).
//
// Route resolution priority follows arch spec §5: user route override >
// recommended_api catalog routing > unsupported (excluded from the routable set,
// kept in diagnostics).
//
// No scheduling lives here; M3 wires the refresh cadence.
package catalog

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"net/url"
	"strings"
	"sync"

	"github.com/router-for-me/CLIProxyAPI/v8/sdk/pluginapi"

	"opencode-go-cliproxyapi/internal/config"
	"opencode-go-cliproxyapi/internal/thinking"
)

// catalogBudgetFloor keeps an undersized max-response-bytes knob from
// freezing stale serving forever: catalogs grow larger than typical
// completion bodies, so the fetch budget never drops below 16 MiB while
// max-response-bytes stays meaningful for completions elsewhere.
const catalogBudgetFloor = 16 << 20

// Route is the upstream protocol a model is served through (FR-004).
type Route string

const (
	RouteChatCompletions Route = "chat-completions"
	RouteMessages        Route = "messages"
	RouteResponses       Route = "responses"
)

// EndpointPath returns the upstream endpoint path for the route (FR-004).
// routeEndpoints maps each route to its upstream endpoint path.
var routeEndpoints = map[Route]string{
	RouteChatCompletions: "/v1/chat/completions",
	RouteMessages:        "/v1/messages",
	RouteResponses:       "/v1/responses",
}

// EndpointPath returns the route's upstream endpoint path, or "" for
// unknown routes.
func (r Route) EndpointPath() string {
	return routeEndpoints[r]
}

func routeFromString(s string) (Route, bool) {
	if _, ok := routeEndpoints[Route(s)]; ok {
		return Route(s), true
	}
	return "", false
}

// ModelRecord is one routable normalized catalog entry (arch §7, FR-003).
type ModelRecord struct {
	PublicID     string
	UpstreamID   string
	DisplayName  string
	Protocol     Route
	EndpointPath string
	ContextLimit int64
	OutputLimit  int64
	InputModes   []string
	OutputModes  []string
	Thinking     *pluginapi.ThinkingSupport
}

// UnsupportedModel is a discovered model excluded from the routable set,
// retained for diagnostics (FR-004, open questions §10).
type UnsupportedModel struct {
	UpstreamID string
	Reason     string
}

// HostClient issues HTTP requests through the host (pluginapi.HTTPDo
// semantics); M3's host callback satisfies it directly.
type HostClient interface {
	Do(ctx context.Context, req pluginapi.HTTPRequest) (pluginapi.HTTPResponse, error)
}

// rawModel tolerantly decodes one catalog entry; unknown fields —
// including protocol/endpoint fields the catalog does not provide — are
// ignored via json tags. Metadata accepts both flat legacy spellings and the
// current native nested limit/modalities/capabilities objects (see
// nativeMetadata and nativeThinking).
type rawModel struct {
	ID               string       `json:"id"`
	DisplayName      string       `json:"display_name"`
	ContextLength    int64        `json:"context_length"`
	MaxOutputTokens  int64        `json:"max_output_tokens"`
	InputModes       []string     `json:"input_modes"`
	OutputModes      []string     `json:"output_modes"`
	InputModalities  []string     `json:"input_modalities"`
	OutputModalities []string     `json:"output_modalities"`
	Thinking         *rawThinking `json:"thinking"`
	// Current OpenCode Go metadata nests limits, modalities, and reasoning
	// capabilities. Kept raw so one malformed object is diagnosed instead of
	// failing the catalog.
	Limit          json.RawMessage `json:"limit"`
	Modalities     json.RawMessage `json:"modalities"`
	Capabilities   json.RawMessage `json:"capabilities"`
	RecommendedAPI json.RawMessage `json:"recommended_api"`
}

// rawThinking tolerantly decodes the optional per-model thinking object;
// pluginapi.ThinkingSupport itself is untagged, so snake_case upstream keys
// are decoded here and mapped field-by-field (partial objects decode to a
// partial struct).
type rawThinking struct {
	Min            *int     `json:"min"`
	Max            *int     `json:"max"`
	ZeroAllowed    *bool    `json:"zero_allowed"`
	DynamicAllowed *bool    `json:"dynamic_allowed"`
	Levels         []string `json:"levels"`
}

// rawCapabilities decodes the native capability envelope; reasoning stays raw
// so malformed or non-object shapes are diagnosed and fall back to the legacy
// thinking field.
type rawCapabilities struct {
	Reasoning json.RawMessage `json:"reasoning"`
}

// rawCapabilityReasoning decodes the native capabilities.reasoning object.
// The default selector is intentionally absent: pluginapi.ThinkingSupport has
// no default field. Budget stays raw so an invalid max is diagnosed without
// discarding the rest of the reasoning metadata.
type rawCapabilityReasoning struct {
	Supported bool            `json:"supported"`
	Effort    []string        `json:"effort"`
	Toggle    bool            `json:"toggle"`
	Budget    json.RawMessage `json:"budget"`
}

// Manager owns the catalog snapshot. All accessors are safe for
// concurrent use alongside Refresh.
type Manager struct {
	cfg    config.Config
	client HostClient

	mu sync.Mutex
	// raw retains the decoded upstream entries behind the current snapshot
	// so SeedFrom can rebuild records against a NEW config (route overrides,
	// protocol flags, and prefix settings may all have changed since the
	// snapshot was built).
	raw    []rawModel
	models []ModelRecord
	// index maps both PublicID and UpstreamID to their record so ID
	// resolution is O(1); rebuilt atomically with models on every swap.
	index map[string]ModelRecord
	unsup []UnsupportedModel
	warns []string
}

// New returns a Manager serving cfg through the host client.
func New(cfg config.Config, client HostClient) *Manager {
	return &Manager{cfg: cfg, client: client}
}

// SeedFrom republishes prev's last-good snapshot into m by REBUILDING every
// record from prev's raw upstream entries through the same
// resolution/validation path a refresh applies, but against m's OWN cfg:
// routes re-resolve (a removed override drops its model), the protocolEnabled
// gate re-applies, PublicIDs recompute under m's prefix, endpoints re-check
// against m's base-url, and collisions/diagnostics regenerate (arch §5).
//
// m keeps its OWN cfg: subsequent Refresh calls use m's base-url/catalog-url/
// protocols/prefix (F5: a failed-refresh reconfigure must adopt the new
// manager rather than keep ticking the old URL). Because seeding rebuilds
// instead of copying, a config change between snapshots takes effect at seed
// time — e.g. a protocol kill-switch flipped during a catalog outage demotes
// its routes immediately instead of serving stale routable records until the
// outage ends.
func (m *Manager) SeedFrom(prev *Manager) {
	prev.mu.Lock()
	raw := prev.raw
	prev.mu.Unlock()
	m.swap(raw)
}

// Refresh fetches and swaps the catalog snapshot. On failure it returns a
// classified, key-free error; the previous snapshot keeps serving while
// catalog.stale-while-unavailable is enabled, otherwise the routable set
// is cleared until the next success (FR-002).
func (m *Manager) Refresh(ctx context.Context, apiKey string) error {
	if m.client == nil {
		// Only direct construction can produce a nil host client
		// (production always wires the bridge); fail loudly through the
		// classified path instead of panicking inside Do.
		return m.fail("host client unavailable")
	}
	req := pluginapi.HTTPRequest{
		Method: http.MethodGet,
		URL:    m.cfg.CatalogURL,
		Headers: http.Header{
			"Authorization": []string{"Bearer " + apiKey},
			"Accept":        []string{"application/json"},
		},
	}
	resp, err := m.client.Do(ctx, req)
	if err != nil {
		return m.fail("network error")
	}
	budget := max(m.cfg.MaxResponseBytes, catalogBudgetFloor)
	if int64(len(resp.Body)) > budget {
		return m.fail("response exceeds max-response-bytes")
	}
	if resp.StatusCode != http.StatusOK {
		return m.fail(fmt.Sprintf("http %d", resp.StatusCode))
	}
	var env struct {
		Data json.RawMessage `json:"data"`
	}
	if err := json.Unmarshal(resp.Body, &env); err != nil {
		return m.fail("invalid json")
	}
	var entries []rawModel
	var warns []string
	if env.Data == nil {
		// Key ABSENCE is upstream shape drift, never an intended clear:
		// clear like an empty plan (swap(nil)) but leave a diagnostic.
		// A present-but-empty array stays silent (tested-intended state).
		warns = append(warns, `upstream catalog response missing "data" field`)
	} else if err := json.Unmarshal(env.Data, &entries); err != nil {
		return m.fail("invalid json")
	}
	m.swap(entries, warns...)
	return nil
}

// fail applies the stale policy and returns the classified error.
func (m *Manager) fail(category string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if !m.cfg.Catalog.StaleWhileUnavailable {
		// Clear the index too — Lookup must stop resolving IDs whose
		// records are gone (FR-002). Raw entries go with them: a cleared
		// snapshot has nothing to seed.
		m.raw, m.models, m.index, m.unsup, m.warns = nil, nil, nil, nil, nil
	}
	return fmt.Errorf("catalog refresh failed: %s", category)
}

// swap builds the new snapshot from decoded entries and installs it
// atomically under the mutex (FR-010 dedup, arch §5 route priority).
// extraWarns are caller-supplied snapshot diagnostics (e.g. decode-level
// shape-drift notices) recorded alongside the per-entry ones.
func (m *Manager) swap(entries []rawModel, extraWarns ...string) {
	models := make([]ModelRecord, 0, len(entries))
	index := make(map[string]ModelRecord, len(entries)*2)
	var unsup []UnsupportedModel
	var warns []string
	warns = append(warns, extraWarns...)
	seen := make(map[string]bool, len(entries))
	for _, e := range entries {
		if e.ID == "" {
			unsup = append(unsup, UnsupportedModel{Reason: "missing id"})
			continue
		}
		if seen[e.ID] {
			warns = append(warns, fmt.Sprintf("duplicate model %q ignored; keeping first occurrence", e.ID))
			continue
		}
		seen[e.ID] = true
		res := m.resolve(e)
		if res.warn != "" {
			warns = append(warns, res.warn)
		}
		if !res.ok {
			unsup = append(unsup, UnsupportedModel{UpstreamID: e.ID, Reason: res.reason})
			continue
		}
		route, endpoint := res.route, res.endpoint
		if !m.protocolEnabled(route) {
			// Flags apply at snapshot build; a stale snapshot kept per
			// FR-002 reflects the flags it was built with until the next
			// successful refresh.
			unsup = append(unsup, UnsupportedModel{
				UpstreamID: e.ID,
				Reason:     fmt.Sprintf("protocol %s disabled by config", route),
			})
			continue
		}
		if endpoint != "" && endpointEscapesBase(m.cfg.BaseURL, endpoint) {
			// The joined URL must stay on the configured upstream
			// authority. Override endpoints flow through here, so they
			// cannot rewrite the URL host — e.g. "/v1@evil.com/x"
			// against a bare-host base-url turns the base into userinfo
			// and would send credentials/prompts to an attacker host
			// (spec 05 §2 trust boundary).
			unsup = append(unsup, UnsupportedModel{
				UpstreamID: e.ID,
				Reason:     "resolved endpoint escapes the configured upstream host",
			})
			continue
		}
		if endpoint == "" {
			endpoint = route.EndpointPath()
		}
		meta, metaWarns := nativeMetadata(e)
		warns = append(warns, metaWarns...)
		thinkingSupport, thinkWarns := nativeThinking(e)
		warns = append(warns, thinkWarns...)
		display := e.DisplayName
		if display == "" {
			display = e.ID
		}
		rec := ModelRecord{
			PublicID:     config.PublicID(m.cfg, e.ID),
			UpstreamID:   e.ID,
			DisplayName:  display,
			Protocol:     route,
			EndpointPath: endpoint,
			ContextLimit: meta.contextLimit,
			OutputLimit:  meta.outputLimit,
			InputModes:   meta.inputModes,
			OutputModes:  meta.outputModes,
			Thinking:     thinkingSupport,
		}
		// With a prefix enabled, one record's PublicID can equal another
		// record's UpstreamID (upstream "foo" and "opencode-go/foo" both
		// claim index key "<prefix>/foo"); last-write-wins would silently
		// misroute. First in catalog order wins (same dedup rule as
		// duplicate IDs); the later record is excluded. Same-role clashes
		// are impossible — distinct upstream IDs and an injective public
		// mapping — so the slot owner always holds the key via its other
		// role, and a record's own public==upstream rewrite is not a clash.
		if other, ok := index[rec.PublicID]; ok {
			reason := fmt.Sprintf("public id %q collides with upstream id %q", rec.PublicID, other.UpstreamID)
			warns = append(warns, reason)
			unsup = append(unsup, UnsupportedModel{UpstreamID: e.ID, Reason: reason})
			continue
		}
		if other, ok := index[rec.UpstreamID]; ok {
			reason := fmt.Sprintf("public id %q collides with upstream id %q", other.PublicID, rec.UpstreamID)
			warns = append(warns, reason)
			unsup = append(unsup, UnsupportedModel{UpstreamID: e.ID, Reason: reason})
			continue
		}
		models = append(models, rec)
		index[rec.PublicID] = rec
		index[rec.UpstreamID] = rec
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	m.raw, m.models, m.index, m.unsup, m.warns = entries, models, index, unsup, warns
}

// protocolEnabled reports whether the resolved route's protocol flag is on
// (spec 04 §4); flags default to true.
func (m *Manager) protocolEnabled(r Route) bool {
	switch r {
	case RouteChatCompletions:
		return m.cfg.Protocols.ChatCompletions
	case RouteMessages:
		return m.cfg.Protocols.Messages
	case RouteResponses:
		return m.cfg.Protocols.Responses
	}
	return true
}

// resolveResult is the outcome of catalog route resolution.
type resolveResult struct {
	route    Route
	endpoint string
	ok       bool
	warn     string
	reason   string
}

// resolve applies route priority strictly: user route override >
// recommended_api catalog routing > unsupported (arch §5).
func (m *Manager) resolve(e rawModel) resolveResult {
	if o, ok := m.cfg.RouteOverrides[e.ID]; ok {
		// Spec 04 §5: an override MUST be visible in diagnostics. Load
		// validation (spec 04 §6) guarantees a known protocol, so the
		// map lookup above is the only decision point here.
		return resolveResult{route: Route(o.Protocol), endpoint: o.Endpoint, ok: true,
			warn: fmt.Sprintf("model %q routed via user override (%s %s)", e.ID, o.Protocol, o.Endpoint)}
	}
	if e.RecommendedAPI == nil {
		return resolveResult{reason: "missing recommended_api"}
	}
	if bytes.Equal(bytes.TrimSpace(e.RecommendedAPI), []byte("null")) {
		return resolveResult{reason: fmt.Sprintf("unsupported recommended_api %q", string(e.RecommendedAPI))}
	}
	var v string
	if err := json.Unmarshal(e.RecommendedAPI, &v); err != nil {
		return resolveResult{reason: fmt.Sprintf("unsupported recommended_api %q", string(e.RecommendedAPI))}
	}
	if route, ok := routeFromString(v); ok {
		return resolveResult{route: route, ok: true}
	}
	if v == "interactions" {
		return resolveResult{route: RouteChatCompletions, ok: true}
	}
	return resolveResult{reason: fmt.Sprintf("unsupported recommended_api %q", v)}
}

// JoinUpstreamURL joins the configured base-url onto an endpoint path and
// is the single source of truth for that join (spec 05 §2): base-url
// already carries the version segment (default .../zen/go/v1, catalog at
// {base}/models), so a leading "/v1" on the endpoint is dropped instead of
// doubled. The authority-escape check (endpointEscapesBase) must parse
// exactly the URL this produces — two independent join formulas would be
// free to drift apart and validate one URL while sending another.
func JoinUpstreamURL(baseURL, endpoint string) string {
	return strings.TrimSuffix(baseURL, "/") + strings.TrimPrefix(endpoint, "/v1")
}

// endpointEscapesBase reports whether joining baseURL with endpoint via
// JoinUpstreamURL would send the request to a different authority or scheme
// than the configured base-url. Any parse failure counts as escaping (fail
// closed).
func endpointEscapesBase(baseURL, endpoint string) bool {
	base, err := url.Parse(baseURL)
	if err != nil {
		return true
	}
	got, err := url.Parse(JoinUpstreamURL(baseURL, endpoint))
	if err != nil {
		return true
	}
	return !strings.EqualFold(got.Host, base.Host) || got.Scheme != base.Scheme
}

func firstNonEmpty(lists ...[]string) []string {
	for _, l := range lists {
		if len(l) > 0 {
			return l
		}
	}
	return nil
}

type modelMetadata struct {
	contextLimit, outputLimit int64
	inputModes, outputModes   []string
}

// nativeMetadata resolves limits and modalities. A valid nested native value
// (limit.context/output, modalities.input/output) takes precedence over the
// legacy flat fields, which remain the fallback. Limits must be positive
// integers; anything else is ignored with a diagnostic. Reasoning
// capabilities are resolved separately by nativeThinking.
func nativeMetadata(e rawModel) (modelMetadata, []string) {
	var warns []string
	var limit struct {
		Context, Output any
	}
	if len(e.Limit) > 0 && string(e.Limit) != "null" {
		if err := json.Unmarshal(e.Limit, &limit); err != nil {
			warns = append(warns, fmt.Sprintf("model %q: ignoring malformed limit metadata", e.ID))
		}
	}
	var modalities struct {
		Input, Output []string
	}
	if len(e.Modalities) > 0 && string(e.Modalities) != "null" {
		if err := json.Unmarshal(e.Modalities, &modalities); err != nil {
			warns = append(warns, fmt.Sprintf("model %q: ignoring malformed modalities metadata", e.ID))
			modalities.Input, modalities.Output = nil, nil
		}
	}
	pick := func(field string, native any, flat int64) int64 {
		if native != nil {
			if n, ok := positiveInt(native); ok {
				return n
			}
			warns = append(warns, fmt.Sprintf("model %q: ignoring invalid limit.%s", e.ID, field))
		}
		if flat > 0 {
			return flat
		}
		return 0
	}
	return modelMetadata{
		contextLimit: pick("context", limit.Context, e.ContextLength),
		outputLimit:  pick("output", limit.Output, e.MaxOutputTokens),
		inputModes:   firstNonEmpty(modalities.Input, e.InputModes, e.InputModalities),
		outputModes:  firstNonEmpty(modalities.Output, e.OutputModes, e.OutputModalities),
	}, warns
}

// positiveInt accepts a JSON number that is a positive integer within int64.
func positiveInt(v any) (int64, bool) {
	f, ok := v.(float64)
	if !ok || f < 1 || f != math.Trunc(f) || f >= math.MaxInt64 {
		return 0, false
	}
	return int64(f), true
}

// nativeThinking resolves a model's reasoning capability. A valid native
// capabilities.reasoning object takes precedence over the legacy top-level
// thinking object; when the native object is absent, non-object, or malformed
// (diagnosed here), the legacy field remains the fallback.
func nativeThinking(e rawModel) (*pluginapi.ThinkingSupport, []string) {
	var warns []string
	if len(e.Capabilities) > 0 && string(bytes.TrimSpace(e.Capabilities)) != "null" {
		var caps rawCapabilities
		if err := json.Unmarshal(e.Capabilities, &caps); err != nil {
			warns = append(warns, fmt.Sprintf("model %q: ignoring malformed capabilities metadata", e.ID))
		} else if r := bytes.TrimSpace(caps.Reasoning); len(r) > 0 && string(r) != "null" {
			var raw rawCapabilityReasoning
			if err := json.Unmarshal(r, &raw); err != nil {
				warns = append(warns, fmt.Sprintf("model %q: ignoring malformed capabilities.reasoning metadata", e.ID))
			} else {
				t, budgetWarns := normalizeCapabilityReasoning(raw, e.ID)
				warns = append(warns, budgetWarns...)
				return t, warns
			}
		}
	}
	return normalizeThinking(e.Thinking), warns
}

// normalizeCapabilityReasoning maps the native capabilities.reasoning object
// onto pluginapi.ThinkingSupport. supported:false (and a supported capability
// with no controls) yields a non-nil empty value. Effort names canonicalize to
// supported levels; toggle and an explicit "none" effort both mark zero
// allowed, a positive budget.max maps to Max with invalid budget values
// diagnosed and ignored, and Min always stays 0.
func normalizeCapabilityReasoning(r rawCapabilityReasoning, modelID string) (*pluginapi.ThinkingSupport, []string) {
	t := &pluginapi.ThinkingSupport{}
	if !r.Supported {
		return t, nil
	}
	t.Levels = thinking.SupportedLevels(&pluginapi.ThinkingSupport{Levels: r.Effort})
	if r.Toggle {
		t.ZeroAllowed = true
	}
	for _, l := range t.Levels {
		if l == "none" {
			t.ZeroAllowed = true
			break
		}
	}
	budgetMax, warns := capabilityBudgetMax(r.Budget, modelID)
	if budgetMax > 0 {
		t.Max = budgetMax
	}
	return t, warns
}

// capabilityBudgetMax decodes budget.max tolerantly. A malformed budget or an
// invalid max is diagnosed and ignored so the rest of the reasoning metadata
// still applies.
func capabilityBudgetMax(raw json.RawMessage, modelID string) (int, []string) {
	b := bytes.TrimSpace(raw)
	if len(b) == 0 || string(b) == "null" {
		return 0, nil
	}
	var budget struct {
		Max json.RawMessage `json:"max"`
	}
	if err := json.Unmarshal(b, &budget); err != nil {
		return 0, []string{fmt.Sprintf("model %q: ignoring malformed capabilities.reasoning.budget metadata", modelID)}
	}
	m := bytes.TrimSpace(budget.Max)
	if len(m) == 0 || string(m) == "null" {
		return 0, nil
	}
	var v any
	if err := json.Unmarshal(m, &v); err != nil {
		return 0, []string{fmt.Sprintf("model %q: ignoring invalid capabilities.reasoning.budget.max", modelID)}
	}
	n, ok := positiveInt(v)
	if !ok || n > int64(^uint(0)>>1) {
		return 0, []string{fmt.Sprintf("model %q: ignoring invalid capabilities.reasoning.budget.max", modelID)}
	}
	return int(n), nil
}

// normalizeThinking converts the decoded legacy top-level raw thinking object
// into its pluginapi form; absent objects yield nil, partial ones a partial
// struct.
func normalizeThinking(rt *rawThinking) *pluginapi.ThinkingSupport {
	if rt == nil {
		return nil
	}
	t := &pluginapi.ThinkingSupport{}
	if rt.Min != nil {
		t.Min = *rt.Min
	}
	if rt.Max != nil {
		t.Max = *rt.Max
	}
	if rt.ZeroAllowed != nil {
		t.ZeroAllowed = *rt.ZeroAllowed
	}
	if rt.DynamicAllowed != nil {
		t.DynamicAllowed = *rt.DynamicAllowed
	}
	if len(rt.Levels) > 0 {
		t.Levels = append([]string(nil), rt.Levels...)
	}
	return t
}

// Models returns the routable snapshot (FR-003 identity fields). The slice
// is a shallow copy; records are rebuilt fresh on every swap and consumers
// treat them as read-only, so nested slices/thinking are shared safely.
func (m *Manager) Models() []ModelRecord {
	m.mu.Lock()
	defer m.mu.Unlock()
	out := make([]ModelRecord, len(m.models))
	copy(out, m.models)
	return out
}

// Lookup resolves an ID to its routable record, accepting the public ID
// (with or without prefix) or the bare upstream ID (FR-003): the PublicID
// key wins over UpstreamID when both exist.
func (m *Manager) Lookup(id string) (ModelRecord, bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	rec, ok := m.index[id]
	return rec, ok
}

// Unsupported returns models excluded from the routable set with reasons.
func (m *Manager) Unsupported() []UnsupportedModel {
	m.mu.Lock()
	defer m.mu.Unlock()
	out := make([]UnsupportedModel, len(m.unsup))
	copy(out, m.unsup)
	return out
}

// Warnings returns dedup and override diagnostics.
func (m *Manager) Warnings() []string {
	m.mu.Lock()
	defer m.mu.Unlock()
	out := make([]string, len(m.warns))
	copy(out, m.warns)
	return out
}
