package relay

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"testing"

	"github.com/tidwall/gjson"
)

func TestResponsesBridgeOutputTokenFloor(t *testing.T) {
	for _, client := range []Format{ChatCompletions, Messages} {
		for _, test := range []struct {
			floor     int
			requested int
			want      int64
		}{
			{floor: 0, requested: 16, want: 128},
			{floor: 32, requested: 16, want: 32},
			{floor: 256, requested: 16, want: 256},
			{floor: 32, requested: 512, want: 512},
		} {
			t.Run(fmt.Sprintf("%s floor %d requested %d", client, test.floor, test.requested), func(t *testing.T) {
				body := []byte(fmt.Sprintf(`{"model":"client","max_tokens":%d,"messages":[{"role":"user","content":"hello"}]}`, test.requested))
				converted, err := RequestWithOptions(context.Background(), client, Responses, "upstream", body, false, RequestOptions{MinOutputTokens: test.floor})
				if err != nil {
					t.Fatal(err)
				}
				if got := gjson.GetBytes(converted, "max_output_tokens").Int(); got != test.want {
					t.Fatalf("max_output_tokens = %d, want %d", got, test.want)
				}
			})
		}
	}
}

func TestResponsesChatStreamRetainsUsageAndFinalizesOnce(t *testing.T) {
	for _, terminalType := range []string{"response.completed", "response.done", "response.incomplete"} {
		t.Run(terminalType, func(t *testing.T) {
			var state any
			var chunks [][]byte
			for _, event := range []string{
				`data: {"type":"response.created","response":{"id":"resp_test","model":"upstream"}}`,
				`data: {"type":"response.output_text.delta","delta":"hello"}`,
				fmt.Sprintf(`data: {"type":%q,"response":{"status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"usage":{"input_tokens":7,"output_tokens":3,"input_tokens_details":{"cached_tokens":2}}}}`, terminalType),
				`data: [DONE]`,
			} {
				chunks = append(chunks, ResponseStream(context.Background(), ChatCompletions, Responses, "upstream", nil, nil, []byte(event), &state)...)
			}
			finishCount := 0
			usageCount := 0
			var content string
			for _, chunk := range chunks {
				payload := bytes.TrimSpace(bytes.TrimPrefix(bytes.TrimSpace(chunk), []byte("data:")))
				content += gjson.GetBytes(payload, "choices.0.delta.content").String()
				if finish := gjson.GetBytes(payload, "choices.0.finish_reason"); finish.String() != "" {
					finishCount++
					if finish.String() != "length" {
						t.Fatalf("finish_reason = %s, want length", finish.Raw)
					}
				}
				if usage := gjson.GetBytes(payload, "usage"); usage.Exists() {
					usageCount++
					if usage.Get("prompt_tokens").Int() != 7 || usage.Get("completion_tokens").Int() != 3 || usage.Get("prompt_tokens_details.cached_tokens").Int() != 2 {
						t.Fatalf("usage = %s", usage.Raw)
					}
				}
			}
			if content != "hello" || finishCount != 1 || usageCount != 1 {
				t.Fatalf("content = %q, finishes = %d, usage chunks = %d", content, finishCount, usageCount)
			}
		})
	}
}

func TestCodexTerminalAliasesRetainPartialOutputAndUsage(t *testing.T) {
	for _, client := range []Format{ChatCompletions, Messages, Responses} {
		for _, terminalType := range []string{"response.done", "response.incomplete"} {
			t.Run(string(client)+" "+terminalType, func(t *testing.T) {
				terminal := []byte(fmt.Sprintf(`{"type":%q,"response":{"id":"resp_partial","object":"response","model":"upstream","status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"partial"}]}],"usage":{"input_tokens":7,"output_tokens":3,"total_tokens":10}}}`, terminalType))
				var state any
				converted := ResponseNonStream(context.Background(), client, ResponsesCodex, "requested", nil, nil, terminal, &state)
				if !json.Valid(converted) || !bytes.Contains(converted, []byte("partial")) {
					t.Fatalf("converted response = %s, want partial output", converted)
				}
				switch client {
				case ChatCompletions:
					if gjson.GetBytes(converted, "choices.0.finish_reason").String() != "length" || gjson.GetBytes(converted, "usage.prompt_tokens").Int() != 7 {
						t.Fatalf("converted response lost status or usage: %s", converted)
					}
				case Messages:
					if gjson.GetBytes(converted, "stop_reason").String() != "max_tokens" || gjson.GetBytes(converted, "usage.input_tokens").Int() != 7 {
						t.Fatalf("converted response lost status or usage: %s", converted)
					}
				case Responses:
					if gjson.GetBytes(converted, "status").String() != "incomplete" || gjson.GetBytes(converted, "usage.input_tokens").Int() != 7 {
						t.Fatalf("converted response lost status or usage: %s", converted)
					}
				}
			})
		}
	}
}

func TestCodexStreamDoneAliasRetainsOutputAndUsage(t *testing.T) {
	for _, client := range []Format{ChatCompletions, Messages, Responses} {
		t.Run(string(client), func(t *testing.T) {
			var state any
			var converted []byte
			for _, event := range []string{
				`data: {"type":"response.created","response":{"id":"resp_alias","model":"upstream"}}`,
				`data: {"type":"response.output_item.added","output_index":0,"item":{"id":"msg_alias","type":"message","role":"assistant","content":[]}}`,
				`data: {"type":"response.content_part.added","output_index":0,"content_index":0,"item_id":"msg_alias","part":{"type":"output_text","text":""}}`,
				`data: {"type":"response.output_text.delta","output_index":0,"content_index":0,"delta":"hello"}`,
				`data: {"type":"response.done","response":{"id":"resp_alias","object":"response","model":"upstream","status":"completed","output":[],"usage":{"input_tokens":7,"output_tokens":3,"total_tokens":10}}}`,
			} {
				for _, chunk := range ResponseStream(context.Background(), client, ResponsesCodex, "upstream", []byte(`{"model":"requested","stream":true,"stream_options":{"include_usage":true}}`), []byte(`{"model":"upstream","stream":true,"input":[]}`), []byte(event), &state) {
					converted = append(converted, chunk...)
				}
			}
			if !bytes.Contains(converted, []byte("hello")) || !bytes.Contains(converted, []byte(`"usage"`)) {
				t.Fatalf("converted stream lost output or usage: %s", converted)
			}
			switch client {
			case ChatCompletions:
				if !bytes.Contains(converted, []byte(`"finish_reason":"stop"`)) {
					t.Fatalf("converted stream did not finish: %s", converted)
				}
			case Messages:
				if !bytes.Contains(converted, []byte("message_stop")) {
					t.Fatalf("converted stream did not finish: %s", converted)
				}
			case Responses:
				if !bytes.Contains(converted, []byte("event: response.completed\ndata: ")) || !bytes.HasSuffix(converted, []byte("\n\n")) {
					t.Fatalf("converted stream lost Responses SSE framing: %q", converted)
				}
				frames := bytes.Split(bytes.TrimSpace(converted), []byte("\n\n"))
				if len(frames) != 5 {
					t.Fatalf("expected 5 SSE frames, got %d: %q", len(frames), converted)
				}
			}
		})
	}
}

func TestCodexToResponsesStreamIgnoresFramingLinesAndFormatsSSEFrames(t *testing.T) {
	var state any
	var converted []byte
	for _, line := range []string{
		": keepalive",
		"event: response.created",
		`data: {"type":"response.created","response":{"id":"resp_1","model":"upstream"}}`,
		"",
		"event: response.output_text.delta",
		`data: {"type":"response.output_text.delta","delta":"hello"}`,
		"",
		"event: response.done",
		`data: {"type":"response.done","response":{"id":"resp_1","model":"upstream","status":"completed","output":[]}}`,
		"",
	} {
		for _, chunk := range ResponseStream(context.Background(), Responses, ResponsesCodex, "upstream", nil, nil, []byte(line), &state) {
			converted = append(converted, chunk...)
		}
	}
	frames := bytes.Split(bytes.TrimSpace(converted), []byte("\n\n"))
	if len(frames) != 3 {
		t.Fatalf("expected 3 SSE frames, got %d: %q", len(frames), converted)
	}
	wantEvents := []string{"response.created", "response.output_text.delta", "response.completed"}
	for i, want := range wantEvents {
		lines := bytes.Split(frames[i], []byte("\n"))
		if len(lines) != 2 || string(lines[0]) != "event: "+want || !bytes.HasPrefix(lines[1], []byte("data: ")) {
			t.Fatalf("frame %d malformed: %q", i, frames[i])
		}
		payload := bytes.TrimPrefix(lines[1], []byte("data: "))
		if !json.Valid(payload) || gjson.GetBytes(payload, "type").String() != want {
			t.Fatalf("frame %d payload invalid: %q", i, payload)
		}
	}
}

func TestRequestConversions(t *testing.T) {
	t.Run("chat to messages", func(t *testing.T) {
		body := []byte(`{"model":"client-model","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}`)
		out, err := Request(context.Background(), ChatCompletions, Messages, "upstream-model", body, false)
		if err != nil {
			t.Fatalf("request conversion failed: %v", err)
		}

		var got struct {
			Model    string `json:"model"`
			Messages []struct {
				Role    string `json:"role"`
				Content []struct {
					Type string `json:"type"`
					Text string `json:"text"`
				} `json:"content"`
			} `json:"messages"`
		}
		if err := json.Unmarshal(out, &got); err != nil {
			t.Fatalf("decode converted request: %v", err)
		}
		if got.Model != "upstream-model" {
			t.Fatalf("model = %q, want upstream-model", got.Model)
		}
		if len(got.Messages) != 1 || got.Messages[0].Role != "user" {
			t.Fatalf("messages = %+v, want one user message", got.Messages)
		}
		if len(got.Messages[0].Content) != 1 || got.Messages[0].Content[0].Text != "hi" {
			t.Fatalf("content = %+v, want text hi", got.Messages[0].Content)
		}
	})

	t.Run("messages to gemini", func(t *testing.T) {
		body := []byte(`{"model":"client-model","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}`)
		out, err := Request(context.Background(), Messages, Gemini, "upstream-model", body, false)
		if err != nil {
			t.Fatalf("request conversion failed: %v", err)
		}

		var got struct {
			Contents []struct {
				Parts []struct {
					Text string `json:"text"`
				} `json:"parts"`
			} `json:"contents"`
			GenerationConfig struct {
				MaxOutputTokens int `json:"maxOutputTokens"`
			} `json:"generationConfig"`
		}
		if err := json.Unmarshal(out, &got); err != nil {
			t.Fatalf("decode converted request: %v", err)
		}
		if len(got.Contents) != 1 || len(got.Contents[0].Parts) != 1 || got.Contents[0].Parts[0].Text != "hi" {
			t.Fatalf("contents = %+v, want text hi", got.Contents)
		}
		if got.GenerationConfig.MaxOutputTokens != 16 {
			t.Fatalf("maxOutputTokens = %d, want 16", got.GenerationConfig.MaxOutputTokens)
		}
	})

	t.Run("responses to chat", func(t *testing.T) {
		body := []byte(`{"model":"client-model","input":[{"role":"user","content":[{"type":"input_text","text":"hi"}]}]}`)
		out, err := Request(context.Background(), Responses, ChatCompletions, "upstream-model", body, false)
		if err != nil {
			t.Fatalf("request conversion failed: %v", err)
		}

		var got struct {
			Messages []struct {
				Role string `json:"role"`
			} `json:"messages"`
		}
		if err := json.Unmarshal(out, &got); err != nil {
			t.Fatalf("decode converted request: %v", err)
		}
		if len(got.Messages) != 1 || got.Messages[0].Role != "user" {
			t.Fatalf("messages = %+v, want one user message", got.Messages)
		}
	})

	t.Run("responses to messages", func(t *testing.T) {
		body := []byte(`{"model":"client-model","input":[{"role":"user","content":[{"type":"input_text","text":"hi"}]}]}`)
		out, err := Request(context.Background(), Responses, Messages, "upstream-model", body, false)
		if err != nil {
			t.Fatalf("request conversion failed: %v", err)
		}

		var got struct {
			Messages []struct {
				Role string `json:"role"`
			} `json:"messages"`
		}
		if err := json.Unmarshal(out, &got); err != nil {
			t.Fatalf("decode converted request: %v", err)
		}
		if len(got.Messages) != 1 || got.Messages[0].Role != "user" {
			t.Fatalf("messages = %+v, want one user message", got.Messages)
		}
	})

	t.Run("chat to responses", func(t *testing.T) {
		body := []byte(`{"model":"client-model","messages":[{"role":"user","content":"hi"}],"max_tokens":16}`)
		out, err := Request(context.Background(), ChatCompletions, Responses, "upstream-model", body, false)
		if err != nil {
			t.Fatalf("request conversion failed: %v", err)
		}

		var got struct {
			Model string `json:"model"`
			Input []struct {
				Role string `json:"role"`
			} `json:"input"`
			Stream bool `json:"stream"`
		}
		if err := json.Unmarshal(out, &got); err != nil {
			t.Fatalf("decode converted request: %v", err)
		}
		if got.Model != "upstream-model" || len(got.Input) != 1 || got.Input[0].Role != "user" {
			t.Fatalf("converted request = %+v, want upstream model and one user input", got)
		}
		if got.Stream {
			t.Fatal("non-stream request must not be converted to a stream request")
		}
	})

	t.Run("messages to responses", func(t *testing.T) {
		body := []byte(`{"model":"client-model","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}`)
		out, err := Request(context.Background(), Messages, Responses, "upstream-model", body, false)
		if err != nil {
			t.Fatalf("request conversion failed: %v", err)
		}

		var got struct {
			Model string `json:"model"`
			Input []struct {
				Role string `json:"role"`
			} `json:"input"`
		}
		if err := json.Unmarshal(out, &got); err != nil {
			t.Fatalf("decode converted request: %v", err)
		}
		if got.Model != "upstream-model" || len(got.Input) != 1 || got.Input[0].Role != "user" {
			t.Fatalf("converted request = %+v, want upstream model and one user input", got)
		}
	})

	t.Run("chat to gemini", func(t *testing.T) {
		body := []byte(`{"model":"client-model","messages":[{"role":"user","content":"hi"}],"max_tokens":16}`)
		out, err := Request(context.Background(), ChatCompletions, Gemini, "upstream-model", body, false)
		if err != nil {
			t.Fatalf("request conversion failed: %v", err)
		}

		var got struct {
			Contents []struct {
				Parts []struct {
					Text string `json:"text"`
				} `json:"parts"`
			} `json:"contents"`
		}
		if err := json.Unmarshal(out, &got); err != nil {
			t.Fatalf("decode converted request: %v", err)
		}
		if len(got.Contents) != 1 || len(got.Contents[0].Parts) != 1 || got.Contents[0].Parts[0].Text != "hi" {
			t.Fatalf("contents = %+v, want text hi", got.Contents)
		}
	})

	t.Run("responses to gemini", func(t *testing.T) {
		body := []byte(`{"model":"client-model","input":[{"role":"user","content":[{"type":"input_text","text":"hi"}]}]}`)
		out, err := Request(context.Background(), Responses, Gemini, "upstream-model", body, false)
		if err != nil {
			t.Fatalf("request conversion failed: %v", err)
		}

		var got struct {
			Contents []struct {
				Parts []struct {
					Text string `json:"text"`
				} `json:"parts"`
			} `json:"contents"`
		}
		if err := json.Unmarshal(out, &got); err != nil {
			t.Fatalf("decode converted request: %v", err)
		}
		if len(got.Contents) != 1 || len(got.Contents[0].Parts) != 1 || got.Contents[0].Parts[0].Text != "hi" {
			t.Fatalf("contents = %+v, want text hi", got.Contents)
		}
	})

	t.Run("responses to codex", func(t *testing.T) {
		body := []byte(`{"model":"client-model","input":[{"role":"user","content":[{"type":"input_text","text":"hi"}]}]}`)
		out, err := Request(context.Background(), Responses, ResponsesCodex, "upstream-model", body, false)
		if err != nil {
			t.Fatalf("request conversion failed: %v", err)
		}

		var got struct {
			Input []struct {
				Role string `json:"role"`
			} `json:"input"`
		}
		if err := json.Unmarshal(out, &got); err != nil {
			t.Fatalf("decode converted request: %v", err)
		}
		if len(got.Input) != 1 || got.Input[0].Role != "user" {
			t.Fatalf("input = %+v, want one user item", got.Input)
		}
	})
}

func TestCustomGatewayPairs(t *testing.T) {
	pairs := []struct {
		name     string
		client   Format
		upstream Format
	}{
		{"messages to chat", Messages, ChatCompletions},
		{"chat to messages", ChatCompletions, Messages},
		{"responses to chat", Responses, ChatCompletions},
		{"responses to messages", Responses, Messages},
		{"chat to responses", ChatCompletions, Responses},
		{"messages to responses", Messages, Responses},
		{"chat to gemini", ChatCompletions, Gemini},
		{"messages to gemini", Messages, Gemini},
		{"responses to gemini", Responses, Gemini},
		{"chat to codex", ChatCompletions, ResponsesCodex},
		{"messages to codex", Messages, ResponsesCodex},
		{"responses to codex", Responses, ResponsesCodex},
	}
	for _, pair := range pairs {
		t.Run(pair.name, func(t *testing.T) {
			if !SupportsRequest(pair.client, pair.upstream) {
				t.Fatalf("missing request converter from %s to %s", pair.client, pair.upstream)
			}
			if !SupportsResponse(pair.client, pair.upstream) {
				t.Fatalf("missing response converter from %s to %s", pair.upstream, pair.client)
			}
			if !SupportsStream(pair.client, pair.upstream) {
				t.Fatalf("missing stream converter from %s to %s", pair.upstream, pair.client)
			}
			if !SupportsNonStream(pair.client, pair.upstream) {
				t.Fatalf("missing non-stream converter from %s to %s", pair.upstream, pair.client)
			}
		})
	}
}

func TestCodexTerminalEventConversions(t *testing.T) {
	terminal := []byte(`{"type":"response.completed","response":{"id":"resp_1","object":"response","model":"gpt-5-codex","output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"hi"}]}],"usage":{"input_tokens":3,"output_tokens":2,"total_tokens":5}}}`)

	t.Run("chat", func(t *testing.T) {
		var state any
		out := ResponseNonStream(context.Background(), ChatCompletions, ResponsesCodex, "requested-model", []byte(`{}`), []byte(`{}`), terminal, &state)
		var got struct {
			Choices []struct {
				Message struct {
					Content string `json:"content"`
				} `json:"message"`
			} `json:"choices"`
		}
		if err := json.Unmarshal(out, &got); err != nil {
			t.Fatalf("decode converted response: %v", err)
		}
		if len(got.Choices) != 1 || got.Choices[0].Message.Content != "hi" {
			t.Fatalf("choices = %+v, want content hi", got.Choices)
		}
	})

	t.Run("messages", func(t *testing.T) {
		var state any
		out := ResponseNonStream(context.Background(), Messages, ResponsesCodex, "requested-model", []byte(`{}`), []byte(`{}`), terminal, &state)
		var got struct {
			Content []struct {
				Text string `json:"text"`
			} `json:"content"`
		}
		if err := json.Unmarshal(out, &got); err != nil {
			t.Fatalf("decode converted response: %v", err)
		}
		if len(got.Content) != 1 || got.Content[0].Text != "hi" {
			t.Fatalf("content = %+v, want text hi", got.Content)
		}
	})

	t.Run("responses", func(t *testing.T) {
		var state any
		out := ResponseNonStream(context.Background(), Responses, ResponsesCodex, "requested-model", []byte(`{}`), []byte(`{}`), terminal, &state)
		if !json.Valid(out) || !bytes.Contains(out, []byte(`"output"`)) {
			t.Fatalf("converted response = %s, want a Responses object", out)
		}
	})
}

func TestResponseConversion(t *testing.T) {
	upstream := []byte(`{"id":"msg_1","type":"message","role":"assistant","model":"claude-x","content":[{"type":"text","text":"hi"}],"stop_reason":"end_turn","usage":{"input_tokens":3,"output_tokens":2}}`)
	var state any
	out := ResponseNonStream(context.Background(), ChatCompletions, Messages, "client-model", []byte(`{}`), []byte(`{}`), upstream, &state)

	var got struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
		Usage struct {
			PromptTokens     int `json:"prompt_tokens"`
			CompletionTokens int `json:"completion_tokens"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(out, &got); err != nil {
		t.Fatalf("decode converted response: %v", err)
	}
	if len(got.Choices) != 1 || got.Choices[0].Message.Content != "hi" {
		t.Fatalf("choices = %+v, want content hi", got.Choices)
	}
	if got.Usage.PromptTokens != 3 || got.Usage.CompletionTokens != 2 {
		t.Fatalf("usage = %+v, want prompt 3 and completion 2", got.Usage)
	}
}
