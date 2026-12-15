//go:build live

package tests_test

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"os"
	"strings"
	"testing"
	"time"
)

type recommendedRoute struct {
	bare       string
	route      string
	clientPath string
	endpoint   string
}

var recommendedRoutedModels = []recommendedRoute{
	{bare: "gemini-4-argon", route: "chat-completions", clientPath: "/v1/chat/completions", endpoint: "/v1/chat/completions"},
	{bare: "claude-haiku-5-5", route: "messages", clientPath: "/v1/messages", endpoint: "/v1/messages"},
	{bare: "muse-ember-1.1-free", route: "responses", clientPath: "/v1/responses", endpoint: "/v1/responses"},
	{bare: "minimax-m3.1-flash", route: "chat-completions", clientPath: "/v1/chat/completions", endpoint: "/v1/chat/completions"},
}

func TestLiveRecommendedAPIModels(t *testing.T) {
	client := &http.Client{Timeout: 30 * time.Second}
	req, err := http.NewRequest(http.MethodGet, cpaHost+"/v1/models", nil)
	if err != nil {
		t.Fatalf("build request: %v", err)
	}
	req.Header.Set("Authorization", "Bearer "+cpaKey)

	resp, err := client.Do(req)
	if err != nil {
		t.Fatalf("request failed: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		t.Fatalf("expected HTTP 200, got %d: %s", resp.StatusCode, string(body))
	}

	var list struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&list); err != nil {
		t.Fatalf("decode JSON: %v", err)
	}

	ids := make(map[string]bool, len(list.Data))
	for _, m := range list.Data {
		ids[m.ID] = true
	}

	var missing []string
	for _, r := range recommendedRoutedModels {
		if !ids[modelID(r.bare)] {
			missing = append(missing, modelID(r.bare))
		}
	}
	excluded := []string{"jev-1.14", "qwen3-embedding-8b"}
	var unexpected []string
	for _, bare := range excluded {
		if ids[modelID(bare)] {
			unexpected = append(unexpected, modelID(bare))
		}
	}
	if len(missing) > 0 {
		t.Fatalf("listed %d models, missing recommended_api routed IDs: %s", len(list.Data), strings.Join(missing, ", "))
	}
	if len(unexpected) > 0 {
		t.Fatalf("listed %d models, non-chat IDs should be excluded but were present: %s", len(list.Data), strings.Join(unexpected, ", "))
	}
	t.Logf("listed %d models, all routed IDs present and non-chat IDs excluded", len(list.Data))
}

func TestLiveRecommendedAPIRouting(t *testing.T) {
	client := &http.Client{Timeout: 60 * time.Second}
	debugLog := os.Getenv("CPA_DEBUG_LOG")

	for _, r := range recommendedRoutedModels {
		r := r
		t.Run(r.bare, func(t *testing.T) {
			time.Sleep(500 * time.Millisecond) // rate pacing

			var offset int64 = -1
			if debugLog != "" {
				if info, err := os.Stat(debugLog); err == nil {
					offset = info.Size()
				} else {
					t.Logf("stat CPA_DEBUG_LOG: %v; skipping route trace check", err)
				}
			}

			req, err := buildRecommendedRequest(r.clientPath, modelID(r.bare))
			if err != nil {
				t.Fatalf("build request: %v", err)
			}
			resp, err := client.Do(req)
			if err != nil {
				t.Fatalf("HTTP request failed: %v", err)
			}
			body, _ := io.ReadAll(resp.Body)
			resp.Body.Close()
			if resp.StatusCode != http.StatusOK {
				t.Fatalf("expected HTTP 200, got %d: %s", resp.StatusCode, string(body))
			}

			if debugLog == "" || offset < 0 {
				t.Logf("%s ok (HTTP 200); CPA_DEBUG_LOG unset, skipping route trace check", r.bare)
				return
			}
			line := waitForResolvedLine(t, debugLog, offset, modelID(r.bare))
			assertResolvedLine(t, line, modelID(r.bare), r.bare, r.route, r.endpoint)
		})
	}
}

func buildRecommendedRequest(path, model string) (*http.Request, error) {
	var payload map[string]any
	switch path {
	case "/v1/messages":
		payload = map[string]any{
			"model":      model,
			"max_tokens": 16,
			"messages": []map[string]string{
				{"role": "user", "content": "hi"},
			},
		}
	case "/v1/responses":
		payload = map[string]any{
			"model":             model,
			"max_output_tokens": 16,
			"input": []map[string]string{
				{"role": "user", "content": "hi"},
			},
		}
	default:
		payload = map[string]any{
			"model": model,
			"messages": []map[string]string{
				{"role": "user", "content": "hi"},
			},
			"max_tokens": 16,
		}
	}
	b, err := json.Marshal(payload)
	if err != nil {
		return nil, err
	}
	req, err := http.NewRequest(http.MethodPost, cpaHost+path, bytes.NewReader(b))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	if path == "/v1/messages" {
		req.Header.Set("x-api-key", cpaKey)
		req.Header.Set("anthropic-version", "2023-06-01")
	} else {
		req.Header.Set("Authorization", "Bearer "+cpaKey)
	}
	return req, nil
}

func waitForResolvedLine(t *testing.T, path string, offset int64, public string) string {
	t.Helper()
	prefix := "executor resolved public_model=" + public + " "
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		f, err := os.Open(path)
		if err != nil {
			t.Fatalf("open debug log: %v", err)
		}
		info, err := f.Stat()
		if err != nil {
			f.Close()
			t.Fatalf("stat open debug log: %v", err)
		}
		if info.Size() < offset {
			f.Close()
			t.Fatal("debug log was truncated during test")
		}
		if _, err := f.Seek(offset, io.SeekStart); err != nil {
			f.Close()
			t.Fatalf("seek debug log: %v", err)
		}
		appended, err := io.ReadAll(f)
		f.Close()
		if err != nil {
			t.Fatalf("read debug log: %v", err)
		}
		for _, line := range strings.Split(string(appended), "\n") {
			if strings.Contains(line, prefix) {
				return line
			}
		}
		time.Sleep(50 * time.Millisecond)
	}
	t.Fatalf("no appended resolved debug line for public_model=%s", public)
	return ""
}

func assertResolvedLine(t *testing.T, line, public, bare, route, endpoint string) {
	t.Helper()
	want := "executor resolved public_model=" + public + " upstream_model=" + bare + " route=" + route + " url="
	if !strings.Contains(line, want) {
		t.Fatalf("resolved debug line = %q, want it to contain %q", line, want)
	}
	idx := strings.Index(line, "url=")
	if idx < 0 {
		t.Fatalf("resolved debug line missing url=: %q", line)
	}
	rest := strings.TrimSpace(line[idx+len("url="):])
	if i := strings.IndexByte(rest, ' '); i >= 0 {
		rest = rest[:i]
	}
	if !strings.HasSuffix(rest, endpoint) {
		t.Fatalf("resolved debug line url=%q, want suffix %q (line=%q)", rest, endpoint, line)
	}
}
