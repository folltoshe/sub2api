package relay

import (
	"bytes"
	"context"

	"github.com/Wei-Shaw/sub2api/internal/pkg/apicompat"
	sdktranslator "github.com/router-for-me/CLIProxyAPI/v8/sdk/translator"
	"github.com/tidwall/gjson"
	"github.com/tidwall/sjson"
)

// RequestOptions supplies account-independent request conversion settings.
type RequestOptions struct {
	MinOutputTokens int
}

// Request converts a client request body into the upstream format.
// client is the schema of body and upstream is the schema of the account.
// model is the resolved upstream model used for model-specific conversion;
// callers must still write it into the request body when the upstream expects it.
func Request(ctx context.Context, client, upstream Format, model string, body []byte, stream bool) ([]byte, error) {
	return RequestWithOptions(ctx, client, upstream, model, body, stream, RequestOptions{})
}

// RequestWithOptions converts a request using the configured output-token floor.
// A non-positive floor preserves the default used by Request.
func RequestWithOptions(ctx context.Context, client, upstream Format, model string, body []byte, stream bool, opts RequestOptions) ([]byte, error) {
	if upstream == Responses {
		minOutputTokens := opts.MinOutputTokens
		if minOutputTokens <= 0 {
			minOutputTokens = apicompat.DefaultMinMaxOutputTokens
		}
		switch client {
		case ChatCompletions:
			return chatCompletionsToResponsesRequestWithMinOutputTokens(model, body, stream, minOutputTokens)
		case Messages:
			return messagesToResponsesRequestWithMinOutputTokens(model, body, stream, minOutputTokens)
		}
	}
	envelope := registry.TranslateRequestEnvelope(
		withContext(ctx),
		sdkFormat(client),
		sdkFormat(upstream),
		sdktranslator.RequestEnvelope{
			Format: sdkFormat(client),
			Model:  model,
			Stream: stream,
			Body:   body,
		},
	)
	return envelope.Body, envelope.Err
}

// ResponseStream converts one upstream streaming payload into client payloads.
// state carries converter state between calls and may be nil.
func ResponseStream(ctx context.Context, client, upstream Format, model string, originalRequest, upstreamRequest, payload []byte, state *any) [][]byte {
	if upstream == ResponsesCodex {
		if client == Responses {
			jsonPayload := responsesSSEPayload(payload)
			if len(jsonPayload) == 0 || bytes.Equal(jsonPayload, []byte("[DONE]")) {
				return nil
			}
		}
		payload = normalizeCodexTerminalAlias(payload)
	}
	chunks := registry.TranslateStream(
		withContext(ctx),
		sdkFormat(upstream),
		sdkFormat(client),
		model,
		originalRequest,
		upstreamRequest,
		payload,
		state,
	)
	if upstream == ResponsesCodex && client == Responses {
		return formatResponsesSSEChunks(chunks)
	}
	return chunks
}

// formatResponsesSSEChunks ensures Codex-to-Responses streaming outputs carry
// complete SSE framing (event + data + blank-line terminator), matching all
// other Responses translators in the registry.
func formatResponsesSSEChunks(chunks [][]byte) [][]byte {
	out := make([][]byte, 0, len(chunks))
	for _, chunk := range chunks {
		if len(chunk) == 0 {
			continue
		}
		if bytes.HasSuffix(chunk, []byte("\n\n")) || bytes.HasSuffix(chunk, []byte("\r\n\r\n")) {
			out = append(out, chunk)
			continue
		}
		jsonPayload := responsesSSEPayload(chunk)
		if len(jsonPayload) == 0 || bytes.Equal(jsonPayload, []byte("[DONE]")) {
			continue
		}
		eventType := gjson.GetBytes(jsonPayload, "type").String()
		var frame []byte
		if eventType != "" {
			frame = make([]byte, 0, len("event: ")+len(eventType)+len("\ndata: ")+len(jsonPayload)+2)
			frame = append(frame, "event: "...)
			frame = append(frame, eventType...)
			frame = append(frame, '\n')
		} else {
			frame = make([]byte, 0, len("data: ")+len(jsonPayload)+2)
		}
		frame = append(frame, "data: "...)
		frame = append(frame, jsonPayload...)
		frame = append(frame, '\n', '\n')
		out = append(out, frame)
	}
	return out
}

// ResponseNonStream converts a complete upstream response body into the client format.
func ResponseNonStream(ctx context.Context, client, upstream Format, model string, originalRequest, upstreamRequest, payload []byte, state *any) []byte {
	if upstream == ResponsesCodex {
		payload = normalizeCodexTerminalAlias(payload)
	}
	return registry.TranslateNonStream(
		withContext(ctx),
		sdkFormat(upstream),
		sdkFormat(client),
		model,
		originalRequest,
		upstreamRequest,
		payload,
		state,
	)
}

// Codex translators accept the HTTP terminal name, while WebSocket bridges
// and compatible upstreams may use its response.done alias.
func normalizeCodexTerminalAlias(payload []byte) []byte {
	jsonPayload := responsesSSEPayload(payload)
	if gjson.GetBytes(jsonPayload, "type").String() != "response.done" {
		return payload
	}
	normalized, err := sjson.SetBytes(jsonPayload, "type", "response.completed")
	if err != nil {
		return payload
	}
	if bytes.HasPrefix(bytes.TrimSpace(payload), []byte("data:")) {
		return append([]byte("data: "), normalized...)
	}
	return normalized
}

// TokenCount converts an upstream token count into the client format.
func TokenCount(ctx context.Context, client, upstream Format, count int64, payload []byte) []byte {
	return registry.TranslateTokenCount(
		withContext(ctx),
		sdkFormat(upstream),
		sdkFormat(client),
		count,
		payload,
	)
}

// SupportsRequest reports whether client requests can be translated to upstream.
func SupportsRequest(client, upstream Format) bool {
	return registry.HasRequestTransformer(sdkFormat(client), sdkFormat(upstream))
}

// SupportsResponse reports whether upstream responses can be translated to client.
func SupportsResponse(client, upstream Format) bool {
	return registry.HasResponseTransformer(sdkFormat(client), sdkFormat(upstream))
}

// SupportsStream reports whether upstream streams can be translated to client.
func SupportsStream(client, upstream Format) bool {
	return registry.HasStreamResponseTransformer(sdkFormat(client), sdkFormat(upstream))
}

// SupportsNonStream reports whether upstream bodies can be translated to client.
func SupportsNonStream(client, upstream Format) bool {
	return registry.HasNonStreamResponseTransformer(sdkFormat(client), sdkFormat(upstream))
}

// SupportsTokenCount reports whether token counts can be translated to client.
func SupportsTokenCount(client, upstream Format) bool {
	return registry.HasTokenCountTransformer(sdkFormat(upstream), sdkFormat(client))
}

// withContext replaces a nil context, which the SDK does not accept.
func withContext(ctx context.Context) context.Context {
	if ctx != nil {
		return ctx
	}
	return context.Background()
}
