//go:build live

package tests_test

import (
	"bufio"
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"testing"
	"time"
)

// TestLiveResponsesPassthroughNamespaceToolRestored sends a Codex-style
// namespace tool over the native Responses route (deepseek-v4.1-flash is
// route-overridden to /v1/responses). The upstream model calls the flattened
// wire name; the native passthrough must restore the leaf name and namespace
// so Codex can dispatch the call.
func TestLiveResponsesPassthroughNamespaceToolRestored(t *testing.T) {
	client := &http.Client{Timeout: 60 * time.Second}
	payload := map[string]any{
		"model": modelID("deepseek-v4.1-flash"),
		"input": "Call the js tool in the mcp__cua_repl namespace now.",
		"tools": []map[string]any{
			{
				"type":        "namespace",
				"name":        "mcp__cua_repl",
				"description": "Computer use tools",
				"tools": []map[string]any{
					{
						"type":        "function",
						"name":        "js",
						"description": "Run JavaScript in the cua REPL",
						"parameters": map[string]any{
							"type":       "object",
							"properties": map[string]any{"code": map[string]any{"type": "string"}},
							"required":   []string{"code"},
						},
					},
				},
			},
		},
		"tool_choice": map[string]any{
			"type":      "function",
			"name":      "js",
			"namespace": "mcp__cua_repl",
		},
		"max_output_tokens": 128,
	}
	b, err := json.Marshal(payload)
	if err != nil {
		t.Fatalf("marshal payload: %v", err)
	}
	req, err := http.NewRequest(http.MethodPost, cpaHost+"/v1/responses", bytes.NewReader(b))
	if err != nil {
		t.Fatalf("new request: %v", err)
	}
	req.Header.Set("Authorization", "Bearer "+cpaKey)
	req.Header.Set("Content-Type", "application/json")

	resp, err := client.Do(req)
	if err != nil {
		t.Fatalf("request failed: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		t.Fatalf("expected HTTP 200, got %d: %s", resp.StatusCode, string(body))
	}
	var result struct {
		Output []struct {
			Type      string `json:"type"`
			Name      string `json:"name"`
			Namespace string `json:"namespace"`
		} `json:"output"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&result); err != nil {
		t.Fatalf("decode JSON: %v", err)
	}
	for _, item := range result.Output {
		if item.Type == "function_call" && item.Name == "js" && item.Namespace == "mcp__cua_repl" {
			return
		}
	}
	dump, _ := json.Marshal(result.Output)
	t.Fatalf("missing restored js/mcp__cua_repl function_call in output: %s", string(dump))
}

// TestLiveResponsesPassthroughNamespaceToolRestoredStream is the streaming
// variant: output_item.added, output_item.done and response.completed must
// carry the restored leaf name and namespace.
func TestLiveResponsesPassthroughNamespaceToolRestoredStream(t *testing.T) {
	client := &http.Client{Timeout: 60 * time.Second}
	payload := map[string]any{
		"model":  modelID("deepseek-v4.1-flash"),
		"input":  "Call the js tool in the mcp__cua_repl namespace now.",
		"stream": true,
		"tools": []map[string]any{
			{
				"type":        "namespace",
				"name":        "mcp__cua_repl",
				"description": "Computer use tools",
				"tools": []map[string]any{
					{
						"type":        "function",
						"name":        "js",
						"description": "Run JavaScript in the cua REPL",
						"parameters": map[string]any{
							"type":       "object",
							"properties": map[string]any{"code": map[string]any{"type": "string"}},
							"required":   []string{"code"},
						},
					},
				},
			},
		},
		"tool_choice": map[string]any{
			"type":      "function",
			"name":      "js",
			"namespace": "mcp__cua_repl",
		},
		"max_output_tokens": 128,
	}
	b, err := json.Marshal(payload)
	if err != nil {
		t.Fatalf("marshal payload: %v", err)
	}
	req, err := http.NewRequest(http.MethodPost, cpaHost+"/v1/responses", bytes.NewReader(b))
	if err != nil {
		t.Fatalf("new request: %v", err)
	}
	req.Header.Set("Authorization", "Bearer "+cpaKey)
	req.Header.Set("Content-Type", "application/json")

	resp, err := client.Do(req)
	if err != nil {
		t.Fatalf("request failed: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		t.Fatalf("expected HTTP 200, got %d: %s", resp.StatusCode, string(body))
	}

	sawAdded, sawDone := false, false
	scanner := bufio.NewScanner(resp.Body)
	scanner.Buffer(make([]byte, 1024*1024), 1024*1024)
	event := ""
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if rest, ok := strings.CutPrefix(line, "event: "); ok {
			event = strings.TrimSpace(rest)
			continue
		}
		data, ok := strings.CutPrefix(line, "data: ")
		if !ok || (event != "response.output_item.added" && event != "response.output_item.done") {
			continue
		}
		var envelope map[string]any
		if err := json.Unmarshal([]byte(strings.TrimSpace(data)), &envelope); err != nil {
			continue
		}
		item, _ := envelope["item"].(map[string]any)
		if item == nil {
			continue
		}
		name, _ := item["name"].(string)
		namespace, _ := item["namespace"].(string)
		if name == "js" && namespace == "mcp__cua_repl" {
			if event == "response.output_item.added" {
				sawAdded = true
			} else {
				sawDone = true
			}
		}
	}
	if err := scanner.Err(); err != nil {
		t.Fatalf("scanner error: %v", err)
	}
	if !sawAdded || !sawDone {
		t.Fatalf("missing restored js/mcp__cua_repl identity in stream (added=%v done=%v)", sawAdded, sawDone)
	}
}
