package service

import (
	"context"
	"net/http"
	"strings"

	"github.com/Wei-Shaw/sub2api/relay"
	"github.com/gin-gonic/gin"
)

// CustomPassHeadersExtraKey controls client headers on custom protocol conversions.
const CustomPassHeadersExtraKey = "custom_pass_headers"

type customCrossProtocolContextKey struct{}

// CustomPassHeadersEnabled reports whether protocol conversions keep client headers.
func (a *Account) CustomPassHeadersEnabled() bool {
	if a == nil || a.Platform != PlatformCustom || a.Extra == nil {
		return false
	}
	if enabled, ok := a.Extra[CustomPassHeadersExtraKey].(bool); ok {
		return enabled
	}
	enabled, _ := a.Extra["gemini_pass_headers"].(bool)
	return enabled
}

func withCustomRelayHeaderPolicy(ctx context.Context, client, upstream relay.Format) context.Context {
	if upstream == relay.ResponsesCodex {
		upstream = relay.Responses
	}
	return context.WithValue(ctx, customCrossProtocolContextKey{}, client != upstream)
}

func customShouldPassClientHeaders(ctx context.Context, account *Account) bool {
	if account == nil || account.Platform != PlatformCustom {
		return false
	}
	crossProtocol, _ := ctx.Value(customCrossProtocolContextKey{}).(bool)
	return !crossProtocol || account.CustomPassHeadersEnabled()
}

// applyCustomRequestHeaders replaces generated identity headers when forwarding
// the client's headers, while retaining authentication and the actual wire format.
func applyCustomRequestHeaders(req *http.Request, c *gin.Context, account *Account) {
	if !customShouldPassClientHeaders(req.Context(), account) {
		return
	}
	headers := make(http.Header)
	if c != nil && c.Request != nil {
		copyCustomPassableHeaders(headers, c.Request.Header)
	}
	for _, key := range []string{"authorization", "x-api-key", "x-goog-api-key", "content-type", "accept"} {
		if value := getHeaderRaw(req.Header, key); value != "" {
			headers.Set(key, value)
		}
	}
	req.Header = headers
	account.ApplyHeaderOverrides(req.Context(), req.Header)
}

func copyCustomPassableHeaders(dst, src http.Header) {
	connectionHeaders := make(map[string]bool)
	for _, value := range src.Values("Connection") {
		for _, key := range strings.Split(value, ",") {
			connectionHeaders[strings.ToLower(strings.TrimSpace(key))] = true
		}
	}
	for key, values := range src {
		lower := strings.ToLower(strings.TrimSpace(key))
		if lower == "" || customHeaderPassthroughBlocked[lower] || connectionHeaders[lower] {
			continue
		}
		for _, value := range values {
			dst.Add(key, value)
		}
	}
}

var customHeaderPassthroughBlocked = map[string]bool{
	"authorization":       true,
	"proxy-authorization": true,
	"cookie":              true,
	"host":                true,
	"content-length":      true,
	"content-type":        true,
	"content-encoding":    true,
	"connection":          true,
	"proxy-connection":    true,
	"keep-alive":          true,
	"te":                  true,
	"trailer":             true,
	"transfer-encoding":   true,
	"upgrade":             true,
	"accept":              true,
	"accept-encoding":     true,
	"x-api-key":           true,
	"x-goog-api-key":      true,
	"anthropic-api-key":   true,
	"x-anthropic-api-key": true,
}
