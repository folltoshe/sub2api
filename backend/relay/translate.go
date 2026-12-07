package relay

import (
	"context"

	sdktranslator "github.com/router-for-me/CLIProxyAPI/v8/sdk/translator"
)

// Request converts a client request body into the upstream format.
// client is the schema of body and upstream is the schema of the account.
// model is the resolved upstream model used for model-specific conversion;
// callers must still write it into the request body when the upstream expects it.
func Request(ctx context.Context, client, upstream Format, model string, body []byte, stream bool) ([]byte, error) {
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
	return registry.TranslateStream(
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

// ResponseNonStream converts a complete upstream response body into the client format.
func ResponseNonStream(ctx context.Context, client, upstream Format, model string, originalRequest, upstreamRequest, payload []byte, state *any) []byte {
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
