//go:build unit

package service

import (
	"bytes"
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/Wei-Shaw/sub2api/internal/config"
	"github.com/Wei-Shaw/sub2api/relay"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"
	"github.com/tidwall/sjson"
)

func TestCustomAccountProtocolEndpoints(t *testing.T) {
	account := &Account{
		Platform: PlatformCustom,
		Type:     AccountTypeAPIKey,
		Credentials: map[string]any{
			"api_key":      "sk-test",
			"base_url":     "https://relay.example/v1",
			"api_protocol": APIProtocolAdaptive,
			"api_base_urls": map[string]any{
				APIProtocolAnthropic: "https://relay.example/anthropic",
				APIProtocolResponses: "https://relay.example/v1",
			},
		},
	}

	require.Equal(t, "https://relay.example/v1", account.GetOpenAIBaseURL())
	require.Equal(t, "https://relay.example/v1", account.GetCNProtocolBaseURL(APIProtocolChatCompletions))
	require.Equal(t, "https://relay.example/anthropic", account.GetCNProtocolBaseURL(APIProtocolAnthropic))
	require.Equal(t, "https://relay.example/v1", account.GetCNProtocolBaseURL(APIProtocolResponses))
	require.Equal(t, "https://relay.example/v1", account.GetCNProtocolBaseURL(APIProtocolGemini))
	require.Equal(t, "https://relay.example/anthropic", account.GetAnthropicProtocolBaseURL())
	require.True(t, account.providerSupportsProtocol(APIProtocolChatCompletions))
	require.True(t, account.providerSupportsProtocol(APIProtocolAnthropic))
	require.True(t, account.providerSupportsProtocol(APIProtocolResponses))
	require.True(t, account.providerSupportsProtocol(APIProtocolGemini))
	require.Equal(t, APIProtocolAdaptive, account.GetAPIProtocol())
	require.True(t, account.routesByModel())
}

func TestCustomAccountSingleBaseURLDerivesAllProtocolTargets(t *testing.T) {
	svc := &OpenAIGatewayService{}
	account := &Account{
		Platform: PlatformCustom,
		Type:     AccountTypeAPIKey,
		Credentials: map[string]any{
			"api_key":      "sk-test",
			"base_url":     "https://relay.example",
			"api_protocol": APIProtocolAdaptive,
		},
	}

	chatURL, err := svc.openAIChatCompletionsTargetURL(account)
	require.NoError(t, err)
	require.Equal(t, "https://relay.example/v1/chat/completions", chatURL)

	require.Equal(t, "https://relay.example/v1/responses", buildOpenAIResponsesURLForPlatform(account.Platform, account.GetCNProtocolBaseURL(APIProtocolResponses)))

	codexURL, err := svc.customCodexTargetURL(account)
	require.NoError(t, err)
	require.Equal(t, "https://relay.example/v1/responses", codexURL)

	anthropicURL, err := svc.nativeAnthropicTargetURL(account)
	require.NoError(t, err)
	require.Equal(t, "https://relay.example/v1/messages", anthropicURL)

	geminiURL, err := svc.customGeminiTargetURL(account, "gemini-2.5-pro", false)
	require.NoError(t, err)
	require.Equal(t, "https://relay.example/v1beta/models/gemini-2.5-pro:generateContent", geminiURL)

	// Per-protocol override takes precedence over base_url.
	account.Credentials["api_base_urls"] = map[string]any{
		APIProtocolAnthropic: "https://claude.example/v1",
	}
	anthropicURL, err = svc.nativeAnthropicTargetURL(account)
	require.NoError(t, err)
	require.Equal(t, "https://claude.example/v1/messages", anthropicURL)
}

func TestCustomAccountWithoutEndpointsDoesNotClaimProtocols(t *testing.T) {
	account := &Account{
		Platform:    PlatformCustom,
		Type:        AccountTypeAPIKey,
		Credentials: map[string]any{"api_key": "sk-test"},
	}

	require.False(t, account.providerSupportsProtocol(APIProtocolChatCompletions))
	require.False(t, account.providerSupportsProtocol(APIProtocolAnthropic))
	require.False(t, account.providerSupportsProtocol(APIProtocolResponses))
	require.False(t, account.providerSupportsProtocol(APIProtocolGemini))
	require.Empty(t, account.GetOpenAIBaseURL())
	require.Empty(t, account.GetAnthropicProtocolBaseURL())
}

func TestCustomAccountGeminiProtocol(t *testing.T) {
	account := &Account{
		Platform: PlatformCustom,
		Type:     AccountTypeAPIKey,
		Credentials: map[string]any{
			"api_key":      "sk-test",
			"api_protocol": APIProtocolGemini,
			"base_url":     "https://gemini.example",
		},
	}
	require.True(t, account.providerSupportsProtocol(APIProtocolGemini))
	require.False(t, account.providerSupportsProtocol(APIProtocolChatCompletions))
	require.Equal(t, APIProtocolGemini, account.GetAPIProtocol())
	require.Equal(t, "https://gemini.example", account.GetCNProtocolBaseURL(APIProtocolGemini))
	require.Empty(t, account.GetOpenAIBaseURL())
}

func TestCustomGeminiTargetURL(t *testing.T) {
	service := &OpenAIGatewayService{}
	account := &Account{
		Platform: PlatformCustom,
		Type:     AccountTypeAPIKey,
		Credentials: map[string]any{
			"api_key": "sk-test",
			"api_base_urls": map[string]any{
				APIProtocolGemini: "https://generativelanguage.googleapis.com",
			},
		},
	}

	target, err := service.customGeminiTargetURL(account, "gemini-2.5-pro", false)
	require.NoError(t, err)
	require.Equal(t, "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:generateContent", target)

	target, err = service.customGeminiTargetURL(account, "gemini-2.5-pro", true)
	require.NoError(t, err)
	require.Equal(t, "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse", target)

	account.Credentials["api_base_urls"] = map[string]any{
		APIProtocolGemini: "https://relay.example/v1beta?key=client-key",
	}
	target, err = service.customGeminiTargetURL(account, "gemini-2.5-pro", false)
	require.NoError(t, err)
	require.Equal(t, "https://relay.example/v1beta/models/gemini-2.5-pro:generateContent?key=client-key", target)

	target, err = service.customGeminiTargetURL(account, "gemini-2.5-pro", true)
	require.NoError(t, err)
	require.Equal(t, "https://relay.example/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse&key=client-key", target)
	for _, base := range []string{"https://relay.example/v1", "https://relay.example/v1/", "https://relay.example/proxy/v1"} {
		account.Credentials["api_base_urls"] = map[string]any{APIProtocolGemini: base}
		for _, stream := range []bool{false, true} {
			target, err = service.customGeminiTargetURL(account, "gemini-2.5-pro", stream)
			require.NoError(t, err)
			expected := strings.TrimSuffix(strings.TrimRight(base, "/"), "/v1") + "/v1beta/models/gemini-2.5-pro:generateContent"
			if stream {
				expected = strings.TrimSuffix(expected, ":generateContent") + ":streamGenerateContent?alt=sse"
			}
			require.Equal(t, expected, target)
		}
	}
}

func TestCustomPassHeadersSetting(t *testing.T) {
	account := &Account{Platform: PlatformCustom, Type: AccountTypeAPIKey}
	require.False(t, account.CustomPassHeadersEnabled())

	account.Extra = map[string]any{"gemini_pass_headers": true}
	require.True(t, account.CustomPassHeadersEnabled())
	account.Extra[CustomPassHeadersExtraKey] = false
	require.False(t, account.CustomPassHeadersEnabled())
	account.Extra[CustomPassHeadersExtraKey] = true
	require.True(t, account.CustomPassHeadersEnabled())
	account.Platform = PlatformOpenAI
	require.False(t, account.CustomPassHeadersEnabled())
}

func TestCopyCustomPassableHeaders(t *testing.T) {
	src := http.Header{
		"X-Client-Trace":      {"trace-1"},
		"Content-Encoding":    {"gzip"},
		"Proxy-Authorization": {"Basic secret"},
		"Authorization":       {"Bearer secret"},
		"X-Goog-Api-Key":      {"client-key"},
		"Connection":          {"X-Connection-Only"},
		"X-Connection-Only":   {"private"},
	}
	dst := http.Header{}
	copyCustomPassableHeaders(dst, src)

	require.Equal(t, "trace-1", dst.Get("X-Client-Trace"))
	require.Empty(t, dst.Get("Content-Encoding"))
	require.Empty(t, dst.Get("Proxy-Authorization"))
	require.Empty(t, dst.Get("Authorization"))
	require.Empty(t, dst.Get("X-Goog-Api-Key"))
	require.Empty(t, dst.Get("X-Connection-Only"))
}

func TestRewriteCustomRelayResponseModel(t *testing.T) {
	chat := []byte(`{"id":"chatcmpl-1","model":"upstream-model","choices":[]}`)
	rewritten := rewriteCustomRelayResponseModel(chat, "requested-model")
	require.JSONEq(t, `{"id":"chatcmpl-1","model":"requested-model","choices":[]}`, string(rewritten))

	claude := []byte("event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"model\":\"upstream-model\"}}\n\n")
	rewritten = rewriteCustomRelayResponseModel(claude, "requested-model")
	require.Contains(t, string(rewritten), "event: message_start")
	require.Contains(t, string(rewritten), `"model":"requested-model"`)

	prettyJSON := []byte("{\n  \"model\": \"upstream-model\",\n  \"output\": []\n}")
	rewritten = rewriteCustomRelayResponseModel(prettyJSON, "requested-model")
	require.Equal(t, "requested-model", gjson.GetBytes(rewritten, "model").String())

	responses := []byte("event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"model\":\"upstream-model\"}}\n\n")
	rewritten = rewriteCustomRelayResponseModel(responses, "requested-model")
	require.Contains(t, string(rewritten), `"model":"requested-model"`)
}

func TestCustomCodexTargetURL(t *testing.T) {
	service := &OpenAIGatewayService{}
	account := &Account{
		Platform: PlatformCustom,
		Type:     AccountTypeAPIKey,
		Credentials: map[string]any{
			"base_url": "https://relay.example",
		},
	}

	target, err := service.customCodexTargetURL(account)
	require.NoError(t, err)
	require.Equal(t, "https://relay.example/v1/responses", target)

	account.Credentials["api_base_urls"] = map[string]any{
		APIProtocolResponses: "https://relay.example/v1",
	}
	target, err = service.customCodexTargetURL(account)
	require.NoError(t, err)
	require.Equal(t, "https://relay.example/v1/responses", target)

	account.Credentials["api_base_urls"] = map[string]any{
		APIProtocolResponses: "https://relay.example/backend-api/codex",
	}
	target, err = service.customCodexTargetURL(account)
	require.NoError(t, err)
	require.Equal(t, "https://relay.example/backend-api/codex/responses", target)
}

func TestCustomCodexResponsesVariant(t *testing.T) {
	standard := &Account{Platform: PlatformCustom}
	format, ok := customRelayUpstreamFormat(standard, APIProtocolResponses)
	require.True(t, ok)
	require.Equal(t, relay.Responses, format)

	codex := &Account{
		Platform:    PlatformCustom,
		Credentials: map[string]any{"responses_variant": "codex"},
	}
	format, ok = customRelayUpstreamFormat(codex, APIProtocolResponses)
	require.True(t, ok)
	require.Equal(t, relay.ResponsesCodex, format)

	format, ok = customRelayUpstreamFormat(codex, APIProtocolAnthropic)
	require.True(t, ok)
	require.Equal(t, relay.Messages, format)

	codex.Credentials[customResponsesVariantCredentialKey] = customResponsesVariantCodexLite
	format, ok = customRelayUpstreamFormat(codex, APIProtocolResponses)
	require.True(t, ok)
	require.Equal(t, relay.ResponsesCodex, format)
}

func TestCustomGeminiOnlyAccountFallsBackToGemini(t *testing.T) {
	account := &Account{
		Platform: PlatformCustom,
		Type:     AccountTypeAPIKey,
		Credentials: map[string]any{
			"api_key": "sk-test",
			"api_base_urls": map[string]any{
				APIProtocolGemini: "https://generativelanguage.googleapis.com",
			},
			"api_protocol": APIProtocolAdaptive,
		},
	}

	require.Equal(t, []string{APIProtocolGemini}, account.modelProtocolSet("gemini-2.5-pro", nil))
}

func TestNonCustomAccountIgnoresGeminiRules(t *testing.T) {
	account := &Account{
		Platform: PlatformKimi,
		Type:     AccountTypeAPIKey,
		Credentials: map[string]any{
			"api_key":      "sk-test",
			"account_mode": AccountModePayG,
			"protocol_rules": []any{
				map[string]any{"pattern": "*", "protocol": APIProtocolGemini},
			},
			"api_protocol": APIProtocolAdaptive,
		},
	}

	require.Equal(t, []string{APIProtocolChatCompletions}, account.modelProtocolSet("claude-3", nil))
}

func TestCustomCodexLiteGatewayEntrypoints(t *testing.T) {
	gin.SetMode(gin.TestMode)
	for _, entry := range []struct {
		name string
		path string
		body string
	}{
		{"chat", "/v1/chat/completions", `{"model":"client-model","messages":[{"role":"user","content":"hi"}]}`},
		{"messages", "/v1/messages", `{"model":"client-model","max_tokens":256,"messages":[{"role":"user","content":"hi"}]}`},
		{"responses", "/v1/responses", `{"model":"client-model","input":"hi"}`},
		{"responses shaped chat", "/v1/chat/completions", `{"model":"client-model","input":"hi"}`},
	} {
		for _, stream := range []bool{false, true} {
			name := entry.name + " buffered"
			if stream {
				name = entry.name + " streaming"
			}
			t.Run(name, func(t *testing.T) {
				body, err := sjson.SetBytes([]byte(entry.body), "stream", stream)
				require.NoError(t, err)
				account := &Account{
					ID: 901, Platform: PlatformCustom, Type: AccountTypeAPIKey,
					Credentials: map[string]any{
						"api_key": "test-key", "api_protocol": APIProtocolResponses,
						"base_url":          "https://relay.example/backend-api/codex",
						"responses_variant": "codex_lite",
						"model_mapping":     map[string]any{"client-model": "routed-model"},
					},
					Extra: map[string]any{CustomPassHeadersExtraKey: true},
				}
				response := `{"id":"resp_custom","object":"response","model":"actual-model","status":"completed","output":[{"id":"msg_custom","type":"message","role":"assistant","content":[{"type":"output_text","text":"hi"}]}],"usage":{"input_tokens":5,"output_tokens":2,"total_tokens":7}}`
				upstream := &httpUpstreamRecorder{resp: &http.Response{
					StatusCode: http.StatusOK, Header: http.Header{"Content-Type": {"text/event-stream"}},
					Body: io.NopCloser(strings.NewReader(
						"event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_custom\",\"model\":\"actual-model\"}}\n\n" +
							"event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"id\":\"msg_custom\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[]}}\n\n" +
							"event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg_custom\",\"output_index\":0,\"content_index\":0,\"delta\":\"hi\"}\n\n" +
							"event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":" + response + "}\n\n")),
				}}
				svc := &OpenAIGatewayService{httpUpstream: upstream, cfg: rawChatCompletionsTestConfig()}
				recorder := httptest.NewRecorder()
				c, _ := gin.CreateTestContext(recorder)
				c.Request = httptest.NewRequest(http.MethodPost, entry.path, bytes.NewReader(body))
				c.Request.Header.Set("User-Agent", "Codex Desktop/0.150.0")
				c.Request.Header.Set("originator", "Codex Desktop")
				c.Request.Header.Set("version", "0.150.0")
				c.Request.Header.Set("session_id", "client-session")
				var result *OpenAIForwardResult
				switch entry.name {
				case "responses":
					result, err = svc.Forward(context.Background(), c, account, body)
				case "messages":
					result, err = svc.ForwardAsAnthropic(context.Background(), c, account, body, "", "")
				default:
					result, err = svc.ForwardAsChatCompletions(context.Background(), c, account, body, "", "")
				}
				require.NoError(t, err)
				require.NotNil(t, result)
				require.Equal(t, "https://relay.example/backend-api/codex/responses", upstream.lastReq.URL.String())
				require.Equal(t, "Bearer test-key", upstream.lastReq.Header.Get("Authorization"))
				require.Equal(t, "true", upstream.lastReq.Header.Get(responsesLiteHeader))
				require.Equal(t, "Codex Desktop/0.150.0", upstream.lastReq.Header.Get("User-Agent"))
				require.Equal(t, "client-session", upstream.lastReq.Header.Get("session_id"))
				require.Equal(t, "routed-model", gjson.GetBytes(upstream.lastBody, "model").String())
				require.True(t, gjson.GetBytes(upstream.lastBody, "stream").Bool())
				require.Equal(t, "all_turns", gjson.GetBytes(upstream.lastBody, "reasoning.context").String())
				require.Equal(t, "false", gjson.GetBytes(upstream.lastBody, "parallel_tool_calls").Raw)
				require.Equal(t, stream, result.Stream)
				require.Equal(t, "/v1/responses", result.UpstreamEndpoint)
				require.Equal(t, "/v1/responses", GetActualOpenAIUpstreamEndpoint(c))
				require.Equal(t, "actual-model", result.UpstreamResponseModel)
				require.Equal(t, 5, result.Usage.InputTokens)
				require.Equal(t, 2, result.Usage.OutputTokens)
				require.Contains(t, recorder.Body.String(), `"model":"client-model"`)
				require.NotContains(t, recorder.Body.String(), "actual-model")
				if stream && entry.name == "responses" {
					frames := strings.Split(strings.TrimSpace(recorder.Body.String()), "\n\n")
					require.Len(t, frames, 4)
					require.True(t, strings.HasPrefix(frames[0], "event: response.created\ndata: "))
					require.True(t, strings.HasPrefix(frames[2], "event: response.output_text.delta\ndata: "))
					require.True(t, strings.HasPrefix(frames[3], "event: response.completed\ndata: "))
					require.True(t, strings.HasSuffix(recorder.Body.String(), "\n\n"))
				}
				if stream && entry.name == "chat" {
					require.Equal(t, 1, strings.Count(recorder.Body.String(), "data: [DONE]"))
				}
				if !stream {
					require.True(t, gjson.ValidBytes(recorder.Body.Bytes()))
				}
			})
		}
	}
}

func TestCustomCodexIdentityHeaders(t *testing.T) {
	for _, identity := range []string{"", "passthrough", "cli", "desktop"} {
		t.Run("identity "+identity, func(t *testing.T) {
			account := &Account{Platform: PlatformCustom, Type: AccountTypeAPIKey, Credentials: map[string]any{
				"api_key": "test-key", "api_protocol": APIProtocolResponses, "base_url": "https://relay.example/v1",
				"responses_variant": "codex_lite", "codex_identity": identity,
			}}
			upstream := &httpUpstreamRecorder{resp: &http.Response{StatusCode: http.StatusOK, Body: http.NoBody}}
			svc := &OpenAIGatewayService{httpUpstream: upstream}
			c, _ := gin.CreateTestContext(httptest.NewRecorder())
			c.Request = httptest.NewRequest(http.MethodPost, "/v1/responses", nil)
			for key, value := range map[string]string{
				"User-Agent": "client-app/1.2", "originator": "client-app", "version": "1.2",
				"OpenAI-Beta": "responses=client", "session_id": "session-1", "X-Codex-Turn-State": "state-1",
				"Authorization": "Bearer client-key", "Cookie": "client-cookie", responsesLiteHeader: "false",
			} {
				c.Request.Header.Set(key, value)
			}
			_, err := svc.sendCustomCodexUpstreamRequest(context.Background(), c, account, []byte(`{}`), true, "")
			require.NoError(t, err)
			headers := upstream.lastReq.Header
			require.Equal(t, "Bearer test-key", headers.Get("Authorization"))
			require.Empty(t, headers.Get("Cookie"))
			require.Equal(t, "session-1", headers.Get("session_id"))
			require.Equal(t, "state-1", headers.Get("X-Codex-Turn-State"))
			require.Equal(t, "true", headers.Get(responsesLiteHeader))
			require.Equal(t, "1.2", headers.Get("version"))
			require.Equal(t, "responses=client", headers.Get("OpenAI-Beta"))
			switch identity {
			case "cli", "desktop":
				originator := "codex-tui"
				if identity == "desktop" {
					originator = "Codex Desktop"
				}
				require.Equal(t, originator, headers.Get("originator"))
				require.True(t, strings.HasPrefix(headers.Get("User-Agent"), originator+"/"+headers.Get("version")))
			default:
				require.Equal(t, "client-app/1.2", headers.Get("User-Agent"))
				require.Equal(t, "client-app", headers.Get("originator"))
				require.Equal(t, "1.2", headers.Get("version"))
				require.Equal(t, "responses=client", headers.Get("OpenAI-Beta"))
			}
		})
	}
}

func TestCustomCodexLiteNamespaceToolsAndValidation(t *testing.T) {
	account := &Account{Platform: PlatformCustom, Type: AccountTypeAPIKey, Credentials: map[string]any{
		"api_key": "test-key", "api_protocol": APIProtocolResponses, "base_url": "https://relay.example/v1", "responses_variant": "codex_lite",
	}}
	for _, tc := range []struct {
		name string
		tool string
		ok   bool
	}{
		{"namespace", `{"type":"namespace","name":"functions","tools":[{"type":"function","name":"lookup","parameters":{"type":"object"}}]}`, true},
		{"unsupported hosted tool", `{"type":"image_generation"}`, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			upstream := &httpUpstreamRecorder{resp: &http.Response{StatusCode: http.StatusOK, Header: http.Header{}, Body: io.NopCloser(strings.NewReader(
				"data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"model\":\"upstream-model\",\"output\":[]}}\n\n"))}}
			svc := &OpenAIGatewayService{httpUpstream: upstream}
			recorder := httptest.NewRecorder()
			c, _ := gin.CreateTestContext(recorder)
			c.Request = httptest.NewRequest(http.MethodPost, "/v1/responses", nil)
			body := []byte(`{"model":"client-model","input":"hi","tools":[` + tc.tool + `]}`)
			_, err := svc.Forward(context.Background(), c, account, body)
			if !tc.ok {
				require.Error(t, err)
				require.Equal(t, http.StatusBadRequest, recorder.Code)
				require.Nil(t, upstream.lastReq)
				return
			}
			require.NoError(t, err)
			require.False(t, gjson.GetBytes(upstream.lastBody, `tools.#(type=="namespace")`).Exists())
			require.Equal(t, "functions", gjson.GetBytes(upstream.lastBody, `input.#(type=="additional_tools").tools.0.name`).String())
		})
	}
}

func TestCustomCodexLiteConnectionProbe(t *testing.T) {
	account := &Account{ID: 902, Platform: PlatformCustom, Type: AccountTypeAPIKey, Credentials: map[string]any{
		"api_key": "test-key", "api_protocol": APIProtocolResponses, "base_url": "https://relay.example/v1",
		"responses_variant": "codex_lite", "codex_identity": "desktop",
	}}
	svc, upstream := adaptiveCNAccountTestService(account, adaptiveCNResponsesTestResponse())
	svc.openaiGatewayService = &OpenAIGatewayService{}
	c, recorder := newTestContext()
	err := svc.TestAccountConnection(c, account.ID, "test-model", "hi", AccountTestModeDefault)
	require.NoError(t, err)
	require.Len(t, upstream.requests, 1)
	require.Equal(t, "https://relay.example/v1/responses", upstream.lastReq.URL.String())
	require.Equal(t, "Codex Desktop", upstream.lastReq.Header.Get("originator"))
	require.Equal(t, "true", upstream.lastReq.Header.Get(responsesLiteHeader))
	require.Equal(t, "all_turns", gjson.GetBytes(upstream.lastBody, "reasoning.context").String())
	require.Contains(t, recorder.Body.String(), `"type":"test_complete"`)
}

func TestCustomRelayStreamTimeoutAndDrain(t *testing.T) {
	for _, tc := range []struct {
		name       string
		buffered   bool
		disconnect bool
	}{
		{name: "stream timeout preserves usage"},
		{name: "disconnect timeout preserves usage", disconnect: true},
		{name: "buffered timeout preserves usage", buffered: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			svc := &OpenAIGatewayService{cfg: &config.Config{Gateway: config.GatewayConfig{StreamDataIntervalTimeout: 1}}}
			upstreamFormat := relay.ChatCompletions
			data := "data: {\"id\":\"chat_1\",\"model\":\"actual-model\",\"choices\":[],\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":3}}\n\n"
			if tc.buffered {
				upstreamFormat = relay.ResponsesCodex
				data = "data: {\"type\":\"response.created\",\"response\":{\"model\":\"actual-model\"}}\n\n"
			}
			reader := newOpenAICompatBlockingReadCloser([]byte(data))
			defer reader.Close()
			resp := &http.Response{StatusCode: http.StatusOK, Header: http.Header{}, Body: reader}
			recorder := httptest.NewRecorder()
			c, _ := gin.CreateTestContext(recorder)
			c.Request = httptest.NewRequest(http.MethodPost, "/v1/responses", nil)
			if tc.disconnect {
				c.Writer = &openAICompatFailingWriter{ResponseWriter: c.Writer, failAfter: 0}
			}
			var result *OpenAIForwardResult
			var err error
			if tc.buffered {
				result, err = svc.handleCustomRelayBufferedStreamingResponse(context.Background(), resp, c, relay.Responses, upstreamFormat, "client-model", "mapped-model", "mapped-model", []byte(`{}`), []byte(`{}`), time.Now())
			} else {
				result, err = svc.handleCustomRelayStreamingResponse(context.Background(), resp, c, relay.Responses, upstreamFormat, "client-model", "mapped-model", "mapped-model", []byte(`{}`), []byte(`{}`), time.Now())
			}
			require.ErrorContains(t, err, "data interval timeout")
			require.NotNil(t, result)
			require.Equal(t, "actual-model", result.UpstreamResponseModel)
			if tc.buffered {
				require.Empty(t, recorder.Body.String())
			} else {
				require.Equal(t, 7, result.Usage.InputTokens)
				require.Equal(t, 3, result.Usage.OutputTokens)
				require.Equal(t, tc.disconnect, result.ClientDisconnect)
			}
		})
	}
}

func TestCustomRelayStreamStopsAtTerminalEvent(t *testing.T) {
	reader := newOpenAICompatBlockingReadCloser([]byte("data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"model\":\"actual-model\",\"output\":[],\"usage\":{\"input_tokens\":4,\"output_tokens\":1}}}\n\n"))
	defer reader.Close()
	svc := &OpenAIGatewayService{cfg: &config.Config{Gateway: config.GatewayConfig{StreamDataIntervalTimeout: 1}}}
	c, _ := gin.CreateTestContext(httptest.NewRecorder())
	c.Request = httptest.NewRequest(http.MethodPost, "/v1/responses", nil)
	result, err := svc.handleCustomRelayBufferedStreamingResponse(context.Background(), &http.Response{Header: http.Header{}, Body: reader}, c, relay.Responses, relay.ResponsesCodex, "client-model", "mapped-model", "mapped-model", []byte(`{}`), []byte(`{}`), time.Now())
	require.NoError(t, err)
	require.Equal(t, 4, result.Usage.InputTokens)
	require.Equal(t, "resp_1", result.ResponseID)
}

func TestCustomRelayStreamingDisconnectStillCollectsUsage(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	upstream := &httpUpstreamRecorder{resp: &http.Response{StatusCode: http.StatusOK, Header: http.Header{}, Body: io.NopCloser(strings.NewReader(
		"data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\",\"model\":\"actual-model\"}}\n\n" +
			"data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"model\":\"actual-model\",\"output\":[],\"usage\":{\"input_tokens\":9,\"output_tokens\":2}}}\n\n"))}}
	svc := &OpenAIGatewayService{httpUpstream: upstream}
	account := &Account{Platform: PlatformCustom, Type: AccountTypeAPIKey, Credentials: map[string]any{
		"api_key": "test-key", "api_protocol": APIProtocolResponses, "base_url": "https://relay.example/v1", "responses_variant": "codex_lite",
	}}
	c, _ := gin.CreateTestContext(httptest.NewRecorder())
	c.Request = httptest.NewRequest(http.MethodPost, "/v1/responses", nil).WithContext(ctx)
	c.Writer = &openAICompatFailingWriter{ResponseWriter: c.Writer, failAfter: 0}
	result, err := svc.forwardCustomViaRelay(ctx, c, account, relay.Responses, relay.ResponsesCodex, []byte(`{"model":"client-model","input":"hi","stream":true}`), "", time.Now())
	require.NoError(t, err)
	require.NoError(t, upstream.lastReq.Context().Err())
	require.True(t, result.ClientDisconnect)
	require.Equal(t, 9, result.Usage.InputTokens)
	require.Equal(t, 2, result.Usage.OutputTokens)
	require.Equal(t, "actual-model", result.UpstreamResponseModel)
}

func TestCustomRelayStreamRejectsTruncatedOrFailedResponse(t *testing.T) {
	for _, tc := range []struct {
		name string
		data string
		err  string
	}{
		{
			name: "truncated", err: "without terminal event",
			data: "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\",\"model\":\"actual-model\"}}\n\n",
		},
		{
			name: "truncated with done sentinel", err: "without terminal event",
			data: "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\",\"model\":\"actual-model\"}}\n\ndata: [DONE]\n\n",
		},
		{
			name: "failed", err: "upstream response failed",
			data: "data: {\"type\":\"response.failed\",\"response\":{\"id\":\"resp_1\",\"model\":\"actual-model\",\"status\":\"failed\",\"usage\":{\"input_tokens\":6,\"output_tokens\":1}}}\n\n",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			svc := &OpenAIGatewayService{}
			recorder := httptest.NewRecorder()
			c, _ := gin.CreateTestContext(recorder)
			c.Request = httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
			result, err := svc.handleCustomRelayStreamingResponse(context.Background(), &http.Response{Header: http.Header{}, Body: io.NopCloser(strings.NewReader(tc.data))}, c, relay.ChatCompletions, relay.ResponsesCodex, "client-model", "mapped-model", "mapped-model", []byte(`{}`), []byte(`{}`), time.Now())
			require.ErrorContains(t, err, tc.err)
			require.NotNil(t, result)
			require.Equal(t, "actual-model", result.UpstreamResponseModel)
			require.NotContains(t, recorder.Body.String(), "[DONE]")
			if tc.name == "failed" {
				require.Equal(t, 6, result.Usage.InputTokens)
			}
		})
	}
}

func TestCustomRelayStreamKeepaliveDuringUpstreamComments(t *testing.T) {
	reader, writer := io.Pipe()
	defer reader.Close()
	defer writer.Close()
	svc := &OpenAIGatewayService{cfg: &config.Config{Gateway: config.GatewayConfig{StreamKeepaliveInterval: 1, StreamDataIntervalTimeout: 3}}}
	recorder := httptest.NewRecorder()
	c, _ := gin.CreateTestContext(recorder)
	c.Request = httptest.NewRequest(http.MethodPost, "/v1/responses", nil)
	finished := make(chan struct{})
	go func() {
		defer close(finished)
		timer := time.NewTimer(1200 * time.Millisecond)
		defer timer.Stop()
		ticker := time.NewTicker(200 * time.Millisecond)
		defer ticker.Stop()
		for {
			select {
			case <-ticker.C:
				if _, err := writer.Write([]byte(": upstream keepalive\n\n")); err != nil {
					return
				}
			case <-timer.C:
				_, _ = writer.Write([]byte("data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"output\":[]}}\n\n"))
				return
			}
		}
	}()
	_, err := svc.handleCustomRelayStreamingResponse(context.Background(), &http.Response{Header: http.Header{}, Body: reader}, c, relay.ChatCompletions, relay.Responses, "client-model", "mapped-model", "mapped-model", []byte(`{}`), []byte(`{}`), time.Now())
	<-finished
	require.NoError(t, err)
	require.Contains(t, recorder.Body.String(), ":\n\n")
}

func TestCustomGeminiRelayResponseConversions(t *testing.T) {
	for _, client := range []struct {
		protocol string
		body     string
	}{
		{APIProtocolChatCompletions, `{"model":"client-model","messages":[{"role":"user","content":"hi"}]}`},
		{APIProtocolAnthropic, `{"model":"client-model","max_tokens":256,"messages":[{"role":"user","content":"hi"}]}`},
		{APIProtocolResponses, `{"model":"client-model","input":"hi"}`},
	} {
		for _, stream := range []bool{false, true} {
			name := client.protocol + " buffered"
			if stream {
				name = client.protocol + " streaming"
			}
			t.Run(name, func(t *testing.T) {
				payload := `{"candidates":[{"index":0,"content":{"role":"model","parts":[{"text":"hello"}]},"finishReason":"STOP"}],"modelVersion":"actual-gemini","usageMetadata":{"promptTokenCount":5,"candidatesTokenCount":2,"totalTokenCount":7}}`
				if stream {
					payload = "data: " + payload + "\n\n"
				}
				upstream := &httpUpstreamRecorder{resp: &http.Response{StatusCode: http.StatusOK, Header: http.Header{}, Body: io.NopCloser(strings.NewReader(payload))}}
				svc := &OpenAIGatewayService{httpUpstream: upstream}
				account := &Account{Platform: PlatformCustom, Type: AccountTypeAPIKey, Credentials: map[string]any{
					"api_key": "test-key", "api_protocol": APIProtocolGemini, "base_url": "https://gemini.example/v1",
					"model_mapping": map[string]any{"client-model": "gemini-upstream"},
				}, Extra: map[string]any{CustomPassHeadersExtraKey: true}}
				recorder := httptest.NewRecorder()
				c, _ := gin.CreateTestContext(recorder)
				c.Request = httptest.NewRequest(http.MethodPost, "/v1/responses", nil)
				c.Request.Header.Set("Authorization", "Bearer client-key")
				c.Request.Header.Set("X-Client-Trace", "trace-1")
				body, err := sjson.SetBytes([]byte(client.body), "stream", stream)
				require.NoError(t, err)
				result, handled, err := svc.forwardCustomRelayIfSupported(context.Background(), c, account, client.protocol, APIProtocolGemini, body, "", time.Now())
				require.True(t, handled)
				require.NoError(t, err)
				require.Equal(t, "test-key", upstream.lastReq.Header.Get("x-goog-api-key"))
				require.Equal(t, "trace-1", upstream.lastReq.Header.Get("X-Client-Trace"))
				require.Empty(t, upstream.lastReq.Header.Get("Authorization"))
				require.Equal(t, "/v1beta/models/gemini-upstream", strings.Split(upstream.lastReq.URL.Path, ":")[0])
				require.Equal(t, "actual-gemini", result.UpstreamResponseModel)
				require.Equal(t, 5, result.Usage.InputTokens)
				require.Equal(t, 2, result.Usage.OutputTokens)
				require.Contains(t, recorder.Body.String(), "hello")
				require.Contains(t, recorder.Body.String(), `"model":"client-model"`)
				require.NotContains(t, recorder.Body.String(), "actual-gemini")
				if stream && client.protocol == APIProtocolAnthropic {
					require.Equal(t, 1, strings.Count(recorder.Body.String(), "event: message_stop"))
				}
			})
		}
	}
}

func TestCustomCodexBufferedResponseRecoversDeltaOnlyOutput(t *testing.T) {
	for _, client := range []relay.Format{relay.ChatCompletions, relay.Messages, relay.Responses} {
		t.Run(string(client), func(t *testing.T) {
			svc := &OpenAIGatewayService{}
			recorder := httptest.NewRecorder()
			c, _ := gin.CreateTestContext(recorder)
			c.Request = httptest.NewRequest(http.MethodPost, "/v1/responses", nil)
			resp := &http.Response{Header: http.Header{}, Body: io.NopCloser(strings.NewReader(
				"data: {\"type\":\"response.output_text.delta\",\"delta\":\"hello\"}\n\n" +
					"data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"model\":\"actual-model\",\"status\":\"completed\",\"output\":[],\"usage\":{\"input_tokens\":4,\"output_tokens\":1}}}\n\n"))}
			result, err := svc.handleCustomRelayBufferedStreamingResponse(context.Background(), resp, c, client, relay.ResponsesCodex, "client-model", "mapped-model", "mapped-model", []byte(`{}`), []byte(`{}`), time.Now())
			require.NoError(t, err)
			require.Equal(t, 4, result.Usage.InputTokens)
			require.Contains(t, recorder.Body.String(), "hello")
			require.Equal(t, "actual-model", result.UpstreamResponseModel)
		})
	}
}

func TestCustomCodexBufferedResponseLimit(t *testing.T) {
	svc := &OpenAIGatewayService{cfg: &config.Config{Gateway: config.GatewayConfig{UpstreamResponseReadMaxBytes: 100}}}
	recorder := httptest.NewRecorder()
	c, _ := gin.CreateTestContext(recorder)
	c.Request = httptest.NewRequest(http.MethodPost, "/v1/responses", nil)
	data := "data: {\"type\":\"response.output_text.delta\",\"delta\":\"" + strings.Repeat("x", 110) + "\"}\n\n"
	resp := &http.Response{Header: http.Header{}, Body: io.NopCloser(strings.NewReader(data))}
	result, err := svc.handleCustomRelayBufferedStreamingResponse(context.Background(), resp, c, relay.Responses, relay.ResponsesCodex, "client-model", "mapped-model", "mapped-model", []byte(`{}`), []byte(`{}`), time.Now())
	require.ErrorIs(t, err, ErrUpstreamResponseBodyTooLarge)
	require.NotNil(t, result)
	require.Equal(t, http.StatusBadGateway, recorder.Code)
}

func TestCustomSameProtocolResponsesKeepRequestedModel(t *testing.T) {
	for _, tc := range []struct {
		protocol string
		response string
		stream   string
	}{
		{
			protocol: APIProtocolChatCompletions,
			response: `{"id":"chat_1","model":"actual-model","choices":[{"index":0,"message":{"role":"assistant","content":"hello"},"finish_reason":"stop"}],"usage":{"prompt_tokens":4,"completion_tokens":1}}`,
			stream:   "data: {\"id\":\"chat_1\",\"model\":\"actual-model\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hello\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":4,\"completion_tokens\":1}}\n\ndata: [DONE]\n\n",
		},
		{
			protocol: APIProtocolAnthropic,
			response: `{"id":"msg_1","type":"message","role":"assistant","model":"actual-model","content":[{"type":"text","text":"hello"}],"stop_reason":"end_turn","usage":{"input_tokens":4,"output_tokens":1}}`,
			stream:   "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"actual-model\",\"content\":[],\"usage\":{\"input_tokens\":4}}}\n\nevent: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hello\"}}\n\nevent: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":1}}\n\nevent: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
		},
		{
			protocol: APIProtocolResponses,
			response: `{"id":"resp_1","object":"response","model":"actual-model","status":"completed","output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"hello"}]}],"usage":{"input_tokens":4,"output_tokens":1}}`,
			stream:   "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\",\"model\":\"actual-model\"}}\n\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"hello\"}\n\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"model\":\"actual-model\",\"status\":\"completed\",\"output\":[{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"hello\"}]}],\"usage\":{\"input_tokens\":4,\"output_tokens\":1}}}\n\n",
		},
	} {
		for _, stream := range []bool{false, true} {
			name := tc.protocol + " buffered"
			payload := tc.response
			if stream {
				name = tc.protocol + " streaming"
				payload = tc.stream
			}
			t.Run(name, func(t *testing.T) {
				resp := &http.Response{StatusCode: http.StatusOK, Header: http.Header{}, Body: io.NopCloser(strings.NewReader(payload))}
				svc := &OpenAIGatewayService{}
				account := &Account{Platform: PlatformCustom, Type: AccountTypeAPIKey}
				recorder := httptest.NewRecorder()
				c, _ := gin.CreateTestContext(recorder)
				c.Request = httptest.NewRequest(http.MethodPost, "/v1/responses", nil)
				var usage OpenAIUsage
				var err error
				switch tc.protocol {
				case APIProtocolChatCompletions:
					var result *OpenAIForwardResult
					if stream {
						result, err = svc.streamRawChatCompletions(c, resp, account, "client-model", "client-model", "client-model", nil, nil, time.Now(), 0)
					} else {
						result, err = svc.bufferRawChatCompletions(c, resp, account, "client-model", "client-model", "client-model", nil, nil, time.Now())
					}
					require.NotNil(t, result)
					usage = result.Usage
				case APIProtocolAnthropic:
					var result *OpenAIForwardResult
					if stream {
						result, err = svc.handleNativeAnthropicStreamingResponse(context.Background(), resp, c, account, "client-model", "client-model", "client-model", nil, time.Now())
					} else {
						result, err = svc.handleNativeAnthropicBufferedResponse(context.Background(), resp, c, account, "client-model", "client-model", "client-model", nil, time.Now())
					}
					require.NotNil(t, result)
					usage = result.Usage
				case APIProtocolResponses:
					if stream {
						result, streamErr := svc.handleStreamingResponse(context.Background(), resp, c, account, time.Now(), "client-model", "client-model")
						err = streamErr
						require.NotNil(t, result)
						usage = *result.usage
					} else {
						result, responseErr := svc.handleNonStreamingResponse(context.Background(), resp, c, account, "client-model", "client-model")
						err = responseErr
						require.NotNil(t, result)
						usage = *result.OpenAIUsage
					}
				}
				require.NoError(t, err)
				require.Contains(t, recorder.Body.String(), `"model":"client-model"`)
				require.NotContains(t, recorder.Body.String(), "actual-model")
				require.Equal(t, "actual-model", observedUpstreamResponseModel(c))
				require.Equal(t, 4, usage.InputTokens)
				require.Equal(t, 1, usage.OutputTokens)
			})
		}
	}
}
