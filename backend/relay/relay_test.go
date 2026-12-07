package relay

import (
	"context"
	"encoding/json"
	"testing"
)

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
