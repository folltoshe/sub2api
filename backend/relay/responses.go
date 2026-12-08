package relay

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"

	"github.com/Wei-Shaw/sub2api/internal/pkg/apicompat"
	sdktranslator "github.com/router-for-me/CLIProxyAPI/v8/sdk/translator"
)

// The CLIProxyAPI registry ships Responses-to-chat/messages converters but not
// the reverse request direction. Custom upstreams need that direction, so the
// adapters below register chat/messages clients against a standard Responses
// upstream using the gateway's existing apicompat converters.
func init() {
	sdktranslator.Register(
		sdktranslator.FormatOpenAI,
		sdktranslator.FormatOpenAIResponse,
		chatCompletionsToResponsesRequest,
		sdktranslator.ResponseTransform{
			Stream:    responsesToChatCompletionsStream,
			NonStream: responsesToChatCompletionsNonStream,
		},
	)
	sdktranslator.Register(
		sdktranslator.FormatClaude,
		sdktranslator.FormatOpenAIResponse,
		messagesToResponsesRequest,
		sdktranslator.ResponseTransform{
			Stream:    responsesToMessagesStream,
			NonStream: responsesToMessagesNonStream,
		},
	)
}

func chatCompletionsToResponsesRequest(model string, rawJSON []byte, stream bool) ([]byte, error) {
	return chatCompletionsToResponsesRequestWithMinOutputTokens(model, rawJSON, stream, apicompat.DefaultMinMaxOutputTokens)
}

func chatCompletionsToResponsesRequestWithMinOutputTokens(model string, rawJSON []byte, stream bool, minOutputTokens int) ([]byte, error) {
	var request apicompat.ChatCompletionsRequest
	if err := json.Unmarshal(rawJSON, &request); err != nil {
		return nil, fmt.Errorf("parse chat completions request: %w", err)
	}
	if model != "" {
		request.Model = model
	}
	converted, err := apicompat.ChatCompletionsToResponsesWithMinOutputTokens(&request, minOutputTokens)
	if err != nil {
		return nil, fmt.Errorf("convert chat completions to responses: %w", err)
	}
	converted.Stream = stream
	return json.Marshal(converted)
}

func messagesToResponsesRequest(model string, rawJSON []byte, stream bool) ([]byte, error) {
	return messagesToResponsesRequestWithMinOutputTokens(model, rawJSON, stream, apicompat.DefaultMinMaxOutputTokens)
}

func messagesToResponsesRequestWithMinOutputTokens(model string, rawJSON []byte, stream bool, minOutputTokens int) ([]byte, error) {
	var request apicompat.AnthropicRequest
	if err := json.Unmarshal(rawJSON, &request); err != nil {
		return nil, fmt.Errorf("parse messages request: %w", err)
	}
	if model != "" {
		request.Model = model
	}
	converted, err := apicompat.AnthropicToResponsesWithOptions(&request, apicompat.AnthropicToResponsesOptions{
		MinOutputTokens:                minOutputTokens,
		DeferReasoningEffortValidation: true,
	})
	if err != nil {
		return nil, fmt.Errorf("convert messages to responses: %w", err)
	}
	converted.Stream = stream
	return json.Marshal(converted)
}

func responsesToChatCompletionsNonStream(_ context.Context, model string, _, _, rawJSON []byte, _ *any) []byte {
	var response apicompat.ResponsesResponse
	if err := json.Unmarshal(rawJSON, &response); err != nil {
		return nil
	}
	converted, err := json.Marshal(apicompat.ResponsesToChatCompletions(&response, model))
	if err != nil {
		return nil
	}
	return converted
}

func responsesToMessagesNonStream(_ context.Context, model string, _, _, rawJSON []byte, _ *any) []byte {
	var response apicompat.ResponsesResponse
	if err := json.Unmarshal(rawJSON, &response); err != nil {
		return nil
	}
	converted, err := json.Marshal(apicompat.ResponsesToAnthropic(&response, model))
	if err != nil {
		return nil
	}
	return converted
}

type responsesToChatStreamState struct {
	state *apicompat.ResponsesEventToChatState
}

func responsesToChatCompletionsStream(_ context.Context, _ string, _, _, rawJSON []byte, param *any) [][]byte {
	if param == nil {
		return nil
	}
	state := ensureResponsesToChatState(param)
	if state.state.Finalized {
		return nil
	}
	payload := responsesSSEPayload(rawJSON)
	if len(payload) == 0 {
		return nil
	}
	if bytes.Equal(payload, []byte("[DONE]")) {
		return chatChunksToSSE(apicompat.FinalizeResponsesChatStream(state.state))
	}

	var event apicompat.ResponsesStreamEvent
	if err := json.Unmarshal(payload, &event); err != nil {
		return nil
	}
	out := chatChunksToSSE(apicompat.ResponsesEventToChatChunks(&event, state.state))
	if isResponsesTerminalEvent(event.Type) {
		out = append(out, chatChunksToSSE(apicompat.FinalizeResponsesChatStream(state.state))...)
	}
	return out
}

type responsesToMessagesStreamState struct {
	state *apicompat.ResponsesEventToAnthropicState
}

func responsesToMessagesStream(_ context.Context, _ string, _, _, rawJSON []byte, param *any) [][]byte {
	if param == nil {
		return nil
	}
	state := ensureResponsesToMessagesState(param)
	payload := responsesSSEPayload(rawJSON)
	if len(payload) == 0 {
		return nil
	}
	if bytes.Equal(payload, []byte("[DONE]")) {
		return anthropicEventsToSSE(apicompat.FinalizeResponsesAnthropicStream(state.state))
	}

	var event apicompat.ResponsesStreamEvent
	if err := json.Unmarshal(payload, &event); err != nil {
		return nil
	}
	out := anthropicEventsToSSE(apicompat.ResponsesEventToAnthropicEvents(&event, state.state))
	if isResponsesTerminalEvent(event.Type) {
		out = append(out, anthropicEventsToSSE(apicompat.FinalizeResponsesAnthropicStream(state.state))...)
	}
	return out
}

func ensureResponsesToChatState(param *any) *responsesToChatStreamState {
	if state, ok := (*param).(*responsesToChatStreamState); ok {
		return state
	}
	state := &responsesToChatStreamState{state: apicompat.NewResponsesEventToChatState()}
	state.state.IncludeUsage = true
	*param = state
	return state
}

func ensureResponsesToMessagesState(param *any) *responsesToMessagesStreamState {
	if state, ok := (*param).(*responsesToMessagesStreamState); ok {
		return state
	}
	state := &responsesToMessagesStreamState{state: apicompat.NewResponsesEventToAnthropicState()}
	*param = state
	return state
}

func responsesSSEPayload(rawJSON []byte) []byte {
	trimmed := bytes.TrimSpace(rawJSON)
	if len(trimmed) == 0 {
		return nil
	}
	if bytes.HasPrefix(trimmed, []byte("data:")) {
		trimmed = bytes.TrimSpace(trimmed[len("data:"):])
	}
	if bytes.Equal(trimmed, []byte("[DONE]")) {
		return trimmed
	}
	if len(trimmed) == 0 || trimmed[0] != '{' {
		return nil
	}
	return trimmed
}

func isResponsesTerminalEvent(eventType string) bool {
	switch eventType {
	case "response.completed", "response.done", "response.incomplete", "response.failed":
		return true
	default:
		return false
	}
}

func chatChunksToSSE(chunks []apicompat.ChatCompletionsChunk) [][]byte {
	out := make([][]byte, 0, len(chunks))
	for _, chunk := range chunks {
		frame, err := apicompat.ChatChunkToSSE(chunk)
		if err != nil {
			continue
		}
		out = append(out, []byte(frame))
	}
	return out
}

func anthropicEventsToSSE(events []apicompat.AnthropicStreamEvent) [][]byte {
	out := make([][]byte, 0, len(events))
	for _, event := range events {
		frame, err := apicompat.ResponsesAnthropicEventToSSE(event)
		if err != nil {
			continue
		}
		out = append(out, []byte(frame))
	}
	return out
}
