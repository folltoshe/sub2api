//go:build unit

package service

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/Wei-Shaw/sub2api/relay"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
)

func TestCustomRequestHeaderPolicy(t *testing.T) {
	for _, client := range []relay.Format{relay.ChatCompletions, relay.Messages, relay.Responses} {
		for _, upstreamFormat := range []relay.Format{relay.ChatCompletions, relay.Messages, relay.Responses, relay.ResponsesCodex, relay.Gemini} {
			for _, enabled := range []bool{false, true} {
				name := string(client) + " to " + string(upstreamFormat) + " disabled"
				if enabled {
					name = string(client) + " to " + string(upstreamFormat) + " enabled"
				}
				t.Run(name, func(t *testing.T) {
					account := &Account{
						Platform: PlatformCustom, Type: AccountTypeAPIKey,
						Credentials: map[string]any{
							"api_key": "upstream-key", "api_protocol": APIProtocolAdaptive,
							"responses_variant": "codex",
							"api_base_urls": map[string]any{
								APIProtocolChatCompletions: "https://relay.example/v1",
								APIProtocolResponses:       "https://relay.example/v1",
								APIProtocolAnthropic:       "https://relay.example",
								APIProtocolGemini:          "https://relay.example/v1beta",
							},
						},
						Extra: map[string]any{CustomPassHeadersExtraKey: enabled},
					}
					upstream := &httpUpstreamRecorder{resp: &http.Response{StatusCode: http.StatusOK, Body: http.NoBody}}
					svc := &OpenAIGatewayService{httpUpstream: upstream}
					c, _ := gin.CreateTestContext(httptest.NewRecorder())
					c.Request = httptest.NewRequest(http.MethodPost, "/v1/responses", nil)
					for key, value := range map[string]string{
						"User-Agent": "client-app/1.2", "originator": "client-app", "version": "0.173.0",
						"OpenAI-Beta": "responses=client", "Anthropic-Version": "2099-01-01",
						"X-Client-Trace": "trace-1", "session_id": "client-session",
						"Authorization": "Bearer client-key", "X-Api-Key": "client-key", "X-Goog-Api-Key": "client-key",
						"Cookie": "client-cookie", "Connection": "X-Connection-Only", "X-Connection-Only": "private",
						"Content-Encoding": "gzip", "Accept": "client/accept", "Content-Type": "client/content",
					} {
						c.Request.Header.Set(key, value)
					}
					c.Request.Header["X-Multi"] = []string{"one", "two"}
					ctx := withCustomRelayHeaderPolicy(context.Background(), client, upstreamFormat)
					resp, err := svc.sendCustomRelayUpstreamRequest(ctx, c, account, upstreamFormat, "test-model", []byte(`{"model":"test-model","messages":[{"role":"user","content":"hi"}],"input":"hi"}`), false)
					require.NoError(t, err)
					defer resp.Body.Close()
					headers := upstream.lastReq.Header
					sameProtocol := client == upstreamFormat || client == relay.Responses && upstreamFormat == relay.ResponsesCodex
					if enabled || sameProtocol {
						require.Equal(t, "trace-1", getHeaderRaw(headers, "x-client-trace"))
						require.Equal(t, "client-app/1.2", getHeaderRaw(headers, "user-agent"))
						require.Equal(t, "client-app", getHeaderRaw(headers, "originator"))
						require.Equal(t, "client-session", getHeaderRaw(headers, "session_id"))
						require.Equal(t, "responses=client", getHeaderRaw(headers, "openai-beta"))
						require.Equal(t, []string{"one", "two"}, headers.Values("X-Multi"))
					} else {
						require.Empty(t, getHeaderRaw(headers, "x-client-trace"))
						require.NotEqual(t, "client-app/1.2", getHeaderRaw(headers, "user-agent"))
						require.NotEqual(t, "client-app", getHeaderRaw(headers, "originator"))
						require.Empty(t, getHeaderRaw(headers, "session_id"))
						if upstreamFormat == relay.Messages {
							require.Equal(t, "2023-06-01", getHeaderRaw(headers, "anthropic-version"))
						}
						if upstreamFormat == relay.ResponsesCodex {
							require.Equal(t, CodexCanonicalClientVersion(), headers.Get("version"))
						}
					}
					require.Equal(t, "application/json", getHeaderRaw(headers, "content-type"))
					require.Equal(t, "application/json", getHeaderRaw(headers, "accept"))
					require.Empty(t, getHeaderRaw(headers, "cookie"))
					require.Empty(t, getHeaderRaw(headers, "connection"))
					require.Empty(t, getHeaderRaw(headers, "x-connection-only"))
					require.Empty(t, getHeaderRaw(headers, "content-encoding"))
					switch upstreamFormat {
					case relay.Messages:
						require.Equal(t, "upstream-key", getHeaderRaw(headers, "x-api-key"))
						require.Empty(t, getHeaderRaw(headers, "authorization"))
					case relay.Gemini:
						require.Equal(t, "upstream-key", getHeaderRaw(headers, "x-goog-api-key"))
						require.Empty(t, getHeaderRaw(headers, "authorization"))
					default:
						require.Equal(t, "Bearer upstream-key", getHeaderRaw(headers, "authorization"))
						require.Empty(t, getHeaderRaw(headers, "x-api-key"))
					}
				})
			}
		}
	}
}

func TestCustomRelayCrossProtocolHeaderPolicy(t *testing.T) {
	for _, enabled := range []bool{false, true} {
		name := "disabled"
		if enabled {
			name = "enabled"
		}
		t.Run(name, func(t *testing.T) {
			account := &Account{Platform: PlatformCustom, Type: AccountTypeAPIKey, Credentials: map[string]any{
				"api_key": "upstream-key", "api_protocol": APIProtocolAnthropic, "base_url": "https://relay.example",
			}, Extra: map[string]any{CustomPassHeadersExtraKey: enabled}}
			upstream := &httpUpstreamRecorder{resp: &http.Response{StatusCode: http.StatusOK, Header: http.Header{}, Body: io.NopCloser(strings.NewReader(
				`{"id":"msg_1","type":"message","role":"assistant","model":"test-model","content":[{"type":"text","text":"hi"}],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}`))}}
			svc := &OpenAIGatewayService{httpUpstream: upstream}
			c, _ := gin.CreateTestContext(httptest.NewRecorder())
			c.Request = httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
			c.Request.Header.Set("X-Client-Trace", "trace-1")
			_, handled, err := svc.forwardCustomRelayIfSupported(context.Background(), c, account, APIProtocolChatCompletions, APIProtocolAnthropic, []byte(`{"model":"test-model","messages":[{"role":"user","content":"hi"}]}`), "", time.Now())
			require.NoError(t, err)
			require.True(t, handled)
			require.NotNil(t, upstream.lastReq)
			require.Equal(t, enabled, getHeaderRaw(upstream.lastReq.Header, "x-client-trace") == "trace-1")
		})
	}
}

func TestCustomCodexDeclaredVersionAndConfiguredFallback(t *testing.T) {
	codexCanonicalUAMu.RLock()
	previous := codexCanonicalUAResolver
	codexCanonicalUAMu.RUnlock()
	t.Cleanup(func() { SetCodexCanonicalUserAgentResolver(previous) })
	SetCodexCanonicalUserAgentResolver(func() string {
		return "codex_cli_rs/0.174.0" + codexCLIUserAgentSuffix
	})
	for _, tc := range []struct {
		name    string
		ua      string
		version string
		want    string
	}{
		{name: "declared header", ua: "codex-tui/0.172.0 (Mac OS 15.5; arm64) terminal (codex-tui; 0.172.0)", version: "0.173.0", want: "0.173.0"},
		{name: "declared official ua", ua: "codex-tui/0.173.0 (Mac OS 15.5; arm64) terminal (codex-tui; 0.173.0)", want: "0.173.0"},
		{name: "missing declaration", ua: "client-app/1.2", want: "0.174.0"},
		{name: "missing headers", want: "0.174.0"},
		{name: "empty official ua version", ua: "codex-tui/", want: "0.174.0"},
	} {
		for _, identity := range []string{"passthrough", "cli", "desktop"} {
			t.Run(tc.name+" "+identity, func(t *testing.T) {
				account := &Account{Platform: PlatformCustom, Credentials: map[string]any{"codex_identity": identity}}
				headers := http.Header{}
				headers.Set("User-Agent", tc.ua)
				headers.Set("version", tc.version)
				headers["Openai-Beta"] = []string{"responses=client", "tools=client"}
				applyCustomCodexHeaders(headers, account)
				require.Equal(t, tc.want, headers.Get("version"))
				require.Equal(t, []string{"responses=client", "tools=client"}, headers.Values("OpenAI-Beta"))
				if identity == "passthrough" {
					if tc.ua != "" {
						require.Equal(t, tc.ua, headers.Get("User-Agent"))
					}
					return
				}
				originator := "codex-tui"
				if identity == "desktop" {
					originator = "Codex Desktop"
				}
				require.Equal(t, originator, headers.Get("originator"))
				require.True(t, strings.HasPrefix(headers.Get("User-Agent"), originator+"/"+tc.want))
				if strings.Contains(tc.ua, "Mac OS") {
					require.Contains(t, headers.Get("User-Agent"), "(Mac OS 15.5; arm64) terminal ("+originator+"; "+tc.want+")")
				}
			})
		}
	}
}
