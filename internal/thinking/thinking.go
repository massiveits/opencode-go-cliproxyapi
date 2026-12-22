// Package thinking maps reasoning budgets to canonical effort levels that a
// target model actually supports (FR-005), clamping derived levels to declared
// capabilities and omitting controls when the model declares no reasoning.
// Conversion core follows the pinned SDK v8.0.0 host tables
// (internal/thinking/convert.go): budget↔level is a fixed threshold mapping,
// never proportional interpolation; the capability-aware layer then clamps
// the derived standard level to the model's supported set.
package thinking

import (
	"slices"
	"strings"

	"github.com/router-for-me/CLIProxyAPI/v8/sdk/pluginapi"
)

// CanonicalLevels is the ordered effort space, weakest to strongest.
// "auto" is deliberately absent: it is a dynamic sentinel, not a rankable level.
var CanonicalLevels = []string{"none", "minimal", "low", "medium", "high", "xhigh", "max"}

// levelBudgetTable ports the host's levelToBudgetMap verbatim
// (SDK internal/thinking/convert.go @ v8.0.0): exact per-level budgets,
// no interpolation.
var levelBudgetTable = map[string]int64{
	"minimal": 512,
	"low":     1024,
	"medium":  8192,
	"high":    24576,
	"xhigh":   32768,
	"max":     128000, // Claude adaptive ceiling; clamped to model Max below
}

// budgetToLevel ports the host's ConvertBudgetToLevel fixed thresholds
// (SDK internal/thinking/convert.go @ v8.0.0: ThresholdMinimal/Low/Medium/
// High = 512/1024/8192/24576): <=512 minimal, <=1024 low, <=8192 medium,
// <=24576 high, else xhigh. Callers handle the -1→auto and 0→none sentinels;
// "max" is never derived from a budget.
func budgetToLevel(budget int64) string {
	switch {
	case budget <= 512:
		return "minimal"
	case budget <= 1024:
		return "low"
	case budget <= 8192:
		return "medium"
	case budget <= 24576:
		return "high"
	default:
		return "xhigh"
	}
}

// clampToSupported returns level unchanged when supported; otherwise the
// nearest supported level by index distance in CanonicalLevels order,
// preferring the weaker level on ties (mirrors SDK validate.go clampLevel).
// An enabled level never clamps to "none"; only enabled levels are candidates.
//
// Domain contract: level is always canonical — a budgetToLevel result or a
// canonical effort name. supported may be empty for a no-reasoning model; the
// empty guard returns "" so callers never index into an empty set.
func clampToSupported(level string, supported []string) string {
	if len(supported) == 0 {
		return ""
	}
	if level != "none" {
		enabled := make([]string, 0, len(supported))
		for _, s := range supported {
			if s != "none" {
				enabled = append(enabled, s)
			}
		}
		supported = enabled
		if len(supported) == 0 {
			return ""
		}
	}
	if slices.Contains(supported, level) {
		return level
	}
	pos := slices.Index(CanonicalLevels, level)
	if pos < 0 {
		return supported[0]
	}
	bestIdx, bestDist := -1, len(CanonicalLevels)+1
	for _, s := range supported {
		idx := slices.Index(CanonicalLevels, s)
		if idx < 0 {
			continue
		}
		dist := pos - idx
		if dist < 0 {
			dist = -dist
		}
		if dist < bestDist || (dist == bestDist && idx < bestIdx) {
			bestIdx, bestDist = idx, dist
		}
	}
	if bestIdx < 0 {
		return supported[0]
	}
	return CanonicalLevels[bestIdx]
}

// hasBudgetControls reports whether ts carries any budget or toggle control
// beyond a bare level list.
func hasBudgetControls(ts *pluginapi.ThinkingSupport) bool {
	return ts != nil && (ts.Min != 0 || ts.Max != 0 || ts.ZeroAllowed || ts.DynamicAllowed)
}

// effectiveLevels returns the mapping ladder used for a capability: the
// canonical declared Levels, the default low/medium/high ladder when the model
// declares budget/toggle capability without discrete levels, or nil when the
// model declares no reasoning capability at all. nil ts is unknown/legacy and
// keeps the default ladder.
func effectiveLevels(ts *pluginapi.ThinkingSupport) []string {
	if ts == nil {
		return defaultLevels()
	}
	if levels := SupportedLevels(ts); len(levels) > 0 {
		return levels
	}
	if hasBudgetControls(ts) {
		return defaultLevels()
	}
	return nil
}

// HasReasoningCapability reports whether the model can represent any enabled
// reasoning effort. nil ts is unknown/legacy and retains the default ladder; a
// non-nil capability with empty canonical Levels and no budget/toggle fields is
// a no-reasoning model.
func HasReasoningCapability(ts *pluginapi.ThinkingSupport) bool {
	return len(effectiveLevels(ts)) > 0
}

func isCanonicalLevel(level string) bool {
	return slices.Contains(CanonicalLevels, level)
}

// EffortFromBudget converts an Anthropic-style thinking budget into the best
// matching effort level for ts (FR-005).
//
//   - nil ts is an unknown/legacy model: the default low/medium/high ladder
//     applies. A non-nil ts with canonical Levels uses those; one with only
//     budget/toggle capability (Min/Max/ZeroAllowed/DynamicAllowed) uses the
//     same default ladder; a non-nil capability with no levels and no
//     capability fields has no reasoning and yields "" for every budget.
//   - budget == -1 with DynamicAllowed returns the "auto" sentinel.
//   - budget <= 0 (reasoning off) returns "none" for reasoning-capable models
//     rather than the lowest level or auto. Callers treat "none" as off and
//     omit reasoning controls; no-reasoning models still yield "".
//   - budget > 0: derive the standard level via the host threshold table
//     (budgetToLevel), then clamp it to the nearest supported level — index
//     distance in CanonicalLevels order, weaker side wins ties. E.g. budget
//     8192 derives "medium"; against Levels {low,high} the distances are
//     equal, so the weaker "low" is returned.
func EffortFromBudget(budget int64, ts *pluginapi.ThinkingSupport) string {
	if !HasReasoningCapability(ts) {
		return ""
	}
	if budget <= 0 {
		if budget == -1 && ts != nil && ts.DynamicAllowed {
			return "auto"
		}
		return "none"
	}
	return clampToSupported(budgetToLevel(budget), effectiveLevels(ts))
}

// BudgetFromEffort maps a client-declared effort level to an Anthropic-style
// budget_tokens value for models whose upstream protocol takes budgets
// (FR-005), using the host levelToBudgetMap exact values (SDK
// internal/thinking/convert.go @ v8.0.0) instead of interpolation. ok is false
// when the effort is unknown or the model has no reasoning capability; callers
// omit reasoning controls in that case rather than raising a local rejection.
//
// Sentinels: "none" always yields (0, true) and bypasses the Min clamp, so an
// explicit off request never becomes enabled thinking. "auto" yields the -1
// dynamic sentinel when DynamicAllowed, otherwise it resolves "medium" against
// the supported/default ladder. "minimal" yields its table value when
// ZeroAllowed is true, otherwise it clamps to the nearest supported level; a
// budget-only or toggle-only capability with no Levels maps minimal directly.
//
// Levels resolve to their exact table values clamped into [Min,Max]: a level
// declared in Levels uses it directly, an undeclared canonical level clamps to
// the nearest supported level (canonical index distance, weaker side wins
// ties), and a budget-only/toggle capability with no Levels maps canonical
// levels directly through the table. Unknown non-canonical levels yield
// (0, false).
func BudgetFromEffort(effort string, ts *pluginapi.ThinkingSupport) (int64, bool) {
	effort = strings.ToLower(strings.TrimSpace(effort))
	if effort == "" {
		return 0, false
	}
	if effort == "none" {
		return 0, true
	}
	if !HasReasoningCapability(ts) {
		return 0, false
	}
	if effort == "auto" {
		if ts != nil && ts.DynamicAllowed {
			return -1, true
		}
		effort = "medium"
	}
	if !isCanonicalLevel(effort) {
		return 0, false
	}
	target := effort
	clamp := true
	switch {
	case ts != nil && len(SupportedLevels(ts)) == 0:
		// Budget-only or toggle-only capability maps canonical levels
		// directly through the table.
		clamp = false
	case effort == "minimal" && ts != nil && ts.ZeroAllowed:
		clamp = false
	}
	if clamp {
		target = clampToSupported(effort, effectiveLevels(ts))
	}
	budget, ok := levelBudgetTable[target]
	if !ok {
		return 0, false
	}
	if ts != nil {
		if ts.Min > 0 && budget < int64(ts.Min) {
			budget = int64(ts.Min)
		}
		if ts.Max > 0 && budget > int64(ts.Max) {
			budget = int64(ts.Max)
		}
	}
	return budget, true
}

// SupportedLevels filters ts.Levels to canonical members in CanonicalLevels
// order. nil ts is an unknown/legacy model and returns the default
// low/medium/high ladder; a non-nil ts returns its canonical levels, which may
// be empty when the model declares no discrete levels.
func SupportedLevels(ts *pluginapi.ThinkingSupport) []string {
	if ts == nil {
		return defaultLevels()
	}
	var out []string
	for _, canon := range CanonicalLevels {
		for _, l := range ts.Levels {
			if strings.EqualFold(strings.TrimSpace(l), canon) {
				out = append(out, canon)
				break
			}
		}
	}
	return out
}

func defaultLevels() []string {
	return []string{"low", "medium", "high"}
}
