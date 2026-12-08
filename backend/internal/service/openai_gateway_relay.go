package service

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"sync/atomic"
	"time"

	"github.com/Wei-Shaw/sub2api/internal/pkg/apicompat"
	"github.com/Wei-Shaw/sub2api/internal/pkg/openai"
	"github.com/Wei-Shaw/sub2api/internal/util/responseheaders"
	"github.com/Wei-Shaw/sub2api/relay"
	"github.com/gin-gonic/gin"
	"github.com/tidwall/gjson"
	"github.com/tidwall/sjson"
)

// customResponsesVariantCredentialKey selects the Responses wire shape used by
// a custom upstream. Codex and Codex Lite use the same Responses endpoint.
const (
	customResponsesVariantCredentialKey = "responses_variant"
	customResponsesVariantCodex         = "codex"
	customResponsesVariantCodexLite     = "codex_lite"
	customCodexIdentityCredentialKey    = "codex_identity"
	customCodexIdentityCLI              = "cli"
	customCodexIdentityDesktop          = "desktop"
)

func (a *Account) customResponsesVariant() string {
	if a == nil {
		return ""
	}
	return strings.TrimSpace(a.GetCredential(customResponsesVariantCredentialKey))
}

func (a *Account) customUsesCodexResponses() bool {
	switch a.customResponsesVariant() {
	case customResponsesVariantCodex, customResponsesVariantCodexLite:
		return true
	default:
		return false
	}
}

// forwardCustomRelayIfSupported routes a custom-platform request through the
// relay translators. It returns handled=false when the pair has no relay
// converter, so callers keep their existing conversion path.
func (s *OpenAIGatewayService) forwardCustomRelayIfSupported(
	ctx context.Context,
	c *gin.Context,
	account *Account,
	clientProtocol string,
	upstreamProtocol string,
	body []byte,
	defaultMappedModel string,
	startTime time.Time,
) (*OpenAIForwardResult, bool, error) {
	if account == nil || account.Platform != PlatformCustom {
		return nil, false, nil
	}
	clientFormat, ok := customRelayFormat(clientProtocol)
	if !ok {
		return nil, false, nil
	}
	upstreamFormat, ok := customRelayUpstreamFormat(account, upstreamProtocol)
	if !ok || clientFormat == upstreamFormat || !relay.SupportsRequest(clientFormat, upstreamFormat) || !relay.SupportsResponse(clientFormat, upstreamFormat) {
		return nil, false, nil
	}
	result, err := s.forwardCustomViaRelay(ctx, c, account, clientFormat, upstreamFormat, body, defaultMappedModel, startTime)
	return result, true, err
}

func customRelayUpstreamFormat(account *Account, protocol string) (relay.Format, bool) {
	format, ok := customRelayFormat(protocol)
	if !ok {
		return "", false
	}
	if format == relay.Responses && account.customUsesCodexResponses() {
		return relay.ResponsesCodex, true
	}
	return format, true
}

func customRelayFormat(protocol string) (relay.Format, bool) {
	switch protocol {
	case APIProtocolChatCompletions:
		return relay.ChatCompletions, true
	case APIProtocolResponses:
		return relay.Responses, true
	case APIProtocolAnthropic:
		return relay.Messages, true
	case APIProtocolGemini:
		return relay.Gemini, true
	default:
		return "", false
	}
}

// customRelayJSONPayload returns the JSON body of a raw or "data:" SSE line.
func customRelayJSONPayload(line []byte) []byte {
	trimmed := bytes.TrimSpace(line)
	if bytes.HasPrefix(trimmed, []byte("data:")) {
		trimmed = bytes.TrimSpace(trimmed[len("data:"):])
	}
	if len(trimmed) == 0 || trimmed[0] != '{' {
		return nil
	}
	return trimmed
}

// observeCustomRelayUpstreamModel records the model the upstream actually
// returned. It must run before any client-facing model rewrite.
func observeCustomRelayUpstreamModel(observer *upstreamResponseModelObserver, upstreamFormat relay.Format, payload []byte) {
	if observer == nil || len(payload) == 0 {
		return
	}
	switch upstreamFormat {
	case relay.ChatCompletions:
		observer.ObserveOpenAI(payload, "")
	case relay.Responses, relay.ResponsesCodex:
		observer.ObserveOpenAI(payload, gjson.GetBytes(payload, "type").String())
	case relay.Messages:
		observer.ObserveAnthropic(payload)
	case relay.Gemini:
		observer.ObserveGemini(payload)
	}
}

// rewriteCustomRelayResponseModel rewrites the model fields a client can see to
// the requested model while keeping SSE framing intact. The upstream-declared
// model stays available to usage records through the response-model observer.
func rewriteCustomRelayResponseModel(chunk []byte, model string) []byte {
	if len(chunk) == 0 || model == "" {
		return chunk
	}
	if payload := bytes.TrimSpace(chunk); gjson.ValidBytes(payload) {
		return rewriteCustomRelayJSONModel(payload, model)
	}
	lines := bytes.SplitAfter(chunk, []byte("\n"))
	changed := false
	for i, line := range lines {
		content := line
		ending := []byte(nil)
		if len(content) > 0 && content[len(content)-1] == '\n' {
			content = content[:len(content)-1]
			ending = []byte("\n")
			if len(content) > 0 && content[len(content)-1] == '\r' {
				content = content[:len(content)-1]
				ending = []byte("\r\n")
			}
		}
		trimmed := bytes.TrimSpace(content)
		if len(trimmed) == 0 {
			continue
		}
		prefix := []byte(nil)
		payload := trimmed
		if bytes.HasPrefix(trimmed, []byte("data:")) {
			prefix = []byte("data: ")
			payload = bytes.TrimSpace(trimmed[len("data:"):])
		}
		rewritten := rewriteCustomRelayJSONModel(payload, model)
		if bytes.Equal(rewritten, payload) {
			continue
		}
		rebuilt := append(append([]byte{}, prefix...), rewritten...)
		rebuilt = append(rebuilt, ending...)
		lines[i] = rebuilt
		changed = true
	}
	if !changed {
		return chunk
	}
	return bytes.Join(lines, nil)
}

func rewriteCustomRelayJSONModel(payload []byte, model string) []byte {
	if len(payload) == 0 || payload[0] != '{' || !gjson.ValidBytes(payload) {
		return payload
	}
	updated := payload
	for _, path := range []string{"model", "response.model", "message.model"} {
		if !gjson.GetBytes(updated, path).Exists() {
			continue
		}
		next, err := sjson.SetBytes(updated, path, model)
		if err != nil {
			continue
		}
		updated = next
	}
	return updated
}

func (s *OpenAIGatewayService) forwardCustomViaRelay(
	ctx context.Context,
	c *gin.Context,
	account *Account,
	clientFormat relay.Format,
	upstreamFormat relay.Format,
	body []byte,
	defaultMappedModel string,
	startTime time.Time,
) (*OpenAIForwardResult, error) {
	originalModel := strings.TrimSpace(gjson.GetBytes(body, "model").String())
	billingModel := resolveOpenAIForwardModel(account, originalModel, defaultMappedModel)
	upstreamModel := strings.TrimSpace(normalizeOpenAIModelForUpstream(account, billingModel))
	if upstreamModel == "" {
		upstreamModel = billingModel
	}
	clientStream := gjson.GetBytes(body, "stream").Bool()
	if clientStream && !relay.SupportsStream(clientFormat, upstreamFormat) {
		return nil, fmt.Errorf("relay has no streaming response converter from %s to %s", upstreamFormat, clientFormat)
	}
	if !clientStream && !relay.SupportsNonStream(clientFormat, upstreamFormat) {
		return nil, fmt.Errorf("relay has no non-stream response converter from %s to %s", upstreamFormat, clientFormat)
	}
	// Codex upstreams only speak SSE. Non-stream clients are buffered from the
	// terminal event and converted to a single JSON response.
	upstreamStream := clientStream || upstreamFormat == relay.ResponsesCodex

	upstreamBody := s.ReplaceModelInBody(body, upstreamModel)
	translatedBody, err := relay.RequestWithOptions(ctx, clientFormat, upstreamFormat, upstreamModel, upstreamBody, upstreamStream, relay.RequestOptions{
		MinOutputTokens: configuredMinOutputTokens(s.cfg),
	})
	if err != nil {
		return nil, fmt.Errorf("relay convert %s request to %s: %w", clientFormat, upstreamFormat, err)
	}
	if len(translatedBody) == 0 {
		return nil, fmt.Errorf("relay convert %s request to %s returned empty body", clientFormat, upstreamFormat)
	}
	if upstreamFormat == relay.ResponsesCodex && account.customResponsesVariant() == customResponsesVariantCodexLite {
		translatedBody, _, err = normalizeOpenAIResponsesLiteToolsPayload(translatedBody)
		if err != nil {
			param := "tools"
			var validationErr *openAIResponsesLiteValidationError
			if errors.As(err, &validationErr) {
				param = validationErr.param
			}
			if clientFormat == relay.Messages {
				c.JSON(http.StatusBadRequest, gin.H{"type": "error", "error": gin.H{"type": "invalid_request_error", "message": err.Error()}})
			} else {
				c.JSON(http.StatusBadRequest, gin.H{"error": gin.H{"type": "invalid_request_error", "message": err.Error(), "param": param}})
			}
			return nil, err
		}
	}

	upstreamCtx := withCustomRelayHeaderPolicy(ctx, clientFormat, upstreamFormat)
	resp, err := s.sendCustomRelayUpstreamRequest(upstreamCtx, c, account, upstreamFormat, upstreamModel, translatedBody, upstreamStream)
	if err != nil {
		return nil, err
	}
	defer func() { _ = resp.Body.Close() }()

	if resp.StatusCode >= http.StatusBadRequest {
		respBody, upstreamMsg := s.readOpenAIUpstreamError(resp)
		if foErr := s.failoverOpenAIUpstreamHTTPError(ctx, c, account, resp, respBody, upstreamMsg, upstreamModel); foErr != nil {
			return nil, foErr
		}
		switch clientFormat {
		case relay.Messages:
			return s.handleAnthropicErrorResponse(resp, c, account, billingModel)
		case relay.ChatCompletions:
			return s.handleChatCompletionsErrorResponse(resp, c, account, billingModel)
		default:
			return s.handleErrorResponse(ctx, resp, c, account, body, billingModel)
		}
	}

	if clientStream {
		return s.handleCustomRelayStreamingResponse(ctx, resp, c, clientFormat, upstreamFormat, originalModel, billingModel, upstreamModel, body, translatedBody, startTime)
	}
	if upstreamStream {
		return s.handleCustomRelayBufferedStreamingResponse(ctx, resp, c, clientFormat, upstreamFormat, originalModel, billingModel, upstreamModel, body, translatedBody, startTime)
	}
	return s.handleCustomRelayNonStreamingResponse(ctx, resp, c, clientFormat, upstreamFormat, originalModel, billingModel, upstreamModel, body, translatedBody, startTime)
}

func (s *OpenAIGatewayService) sendCustomRelayUpstreamRequest(
	ctx context.Context,
	c *gin.Context,
	account *Account,
	upstreamFormat relay.Format,
	model string,
	body []byte,
	stream bool,
) (*http.Response, error) {
	// Streaming responses must keep draining the upstream after the client
	// disconnects so usage still reaches billing.
	upstreamCtx, releaseUpstreamCtx := detachStreamUpstreamContext(ctx, stream)
	defer releaseUpstreamCtx()
	proxyURL := ""
	if account.ProxyID != nil && account.Proxy != nil {
		proxyURL = account.Proxy.URL()
	}

	switch upstreamFormat {
	case relay.ChatCompletions:
		SetActualOpenAIUpstreamEndpoint(c, "/v1/chat/completions")
		if stream {
			var err error
			body, err = ensureOpenAIChatStreamUsage(body)
			if err != nil {
				return nil, fmt.Errorf("enable stream usage: %w", err)
			}
		}
		apiKey, targetURL, err := s.resolveCCFallbackTarget(account)
		if err != nil {
			return nil, err
		}
		return s.sendCCUpstreamRequest(upstreamCtx, c, account, targetURL, body, stream, apiKey, strings.TrimSpace(account.GetOpenAIUserAgent()), "")
	case relay.Responses:
		SetActualOpenAIUpstreamEndpoint(c, openAIResponsesUpstreamEndpoint)
		token, _, err := s.GetAccessToken(ctx, account)
		if err != nil {
			return nil, fmt.Errorf("resolve upstream token: %w", err)
		}
		req, err := s.buildUpstreamRequest(upstreamCtx, c, account, body, token, stream, "", false)
		if err != nil {
			return nil, err
		}
		if stream {
			req.Header.Set("Accept", "text/event-stream")
		} else {
			req.Header.Set("Accept", "application/json")
		}
		resp, err := s.doOpenAIUpstream(req, proxyURL, account)
		if err != nil {
			return nil, s.handleOpenAIUpstreamTransportError(ctx, c, account, err, false)
		}
		return resp, nil
	case relay.ResponsesCodex:
		return s.sendCustomCodexUpstreamRequest(upstreamCtx, c, account, body, stream, proxyURL)
	case relay.Messages:
		SetActualOpenAIUpstreamEndpoint(c, "/v1/messages")
		apiKey := strings.TrimSpace(account.GetOpenAIProtocolAPIKey())
		if apiKey == "" {
			return nil, fmt.Errorf("account %d missing api_key", account.ID)
		}
		targetURL, err := s.nativeAnthropicTargetURL(account)
		if err != nil {
			return nil, err
		}
		req, _, err := s.buildNativeAnthropicUpstreamRequest(upstreamCtx, c, account, body, apiKey, targetURL)
		if err != nil {
			return nil, err
		}
		if stream {
			req.Header.Set("Accept", "text/event-stream")
		} else {
			req.Header.Set("Accept", "application/json")
		}
		resp, err := s.doOpenAIUpstream(req, proxyURL, account)
		if err != nil {
			return nil, s.handleOpenAIUpstreamTransportError(ctx, c, account, err, false)
		}
		return resp, nil
	case relay.Gemini:
		SetActualOpenAIUpstreamEndpoint(c, "/v1beta/models")
		apiKey := strings.TrimSpace(account.GetOpenAIProtocolAPIKey())
		if apiKey == "" {
			return nil, fmt.Errorf("account %d missing api_key", account.ID)
		}
		targetURL, err := s.customGeminiTargetURL(account, model, stream)
		if err != nil {
			return nil, err
		}
		profile := HTTPUpstreamProfileDefault
		if stream {
			profile = HTTPUpstreamProfileLongStream
		}
		req, err := http.NewRequestWithContext(WithHTTPUpstreamProfile(upstreamCtx, profile), http.MethodPost, targetURL, bytes.NewReader(body))
		if err != nil {
			return nil, fmt.Errorf("build gemini upstream request: %w", err)
		}
		req.Header.Set("Content-Type", "application/json")
		if stream {
			req.Header.Set("Accept", "text/event-stream")
		} else {
			req.Header.Set("Accept", "application/json")
		}
		req.Header.Set("x-goog-api-key", apiKey)
		account.ApplyHeaderOverrides(req.Context(), req.Header)
		applyCustomRequestHeaders(req, c, account)
		resp, err := s.doOpenAIUpstream(req, proxyURL, account)
		if err != nil {
			return nil, s.handleOpenAIUpstreamTransportError(ctx, c, account, err, false)
		}
		return resp, nil
	default:
		return nil, fmt.Errorf("unsupported relay upstream format %q", upstreamFormat)
	}
}

// sendCustomCodexUpstreamRequest posts to the Codex Responses endpoint using
// the same base URL as the account's native Responses endpoint. The Codex wire
// shape is selected by the relay converter before this call.
func (s *OpenAIGatewayService) sendCustomCodexUpstreamRequest(
	ctx context.Context,
	c *gin.Context,
	account *Account,
	body []byte,
	stream bool,
	proxyURL string,
) (*http.Response, error) {
	SetActualOpenAIUpstreamEndpoint(c, openAIResponsesUpstreamEndpoint)
	token, _, err := s.GetAccessToken(ctx, account)
	if err != nil {
		return nil, fmt.Errorf("resolve upstream token: %w", err)
	}
	targetURL, err := s.customCodexTargetURL(account)
	if err != nil {
		return nil, err
	}
	req, err := http.NewRequestWithContext(WithHTTPUpstreamProfile(ctx, HTTPUpstreamProfileOpenAI), http.MethodPost, targetURL, bytes.NewReader(body))
	if err != nil {
		return nil, fmt.Errorf("build codex upstream request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")
	if stream {
		req.Header.Set("Accept", "text/event-stream")
	} else {
		req.Header.Set("Accept", "application/json")
	}
	req.Header.Set("Authorization", "Bearer "+token)
	account.ApplyHeaderOverrides(req.Context(), req.Header)
	applyCustomRequestHeaders(req, c, account)
	applyCustomCodexHeaders(req.Header, account)

	resp, err := s.doOpenAIUpstream(req, proxyURL, account)
	if err != nil {
		return nil, s.handleOpenAIUpstreamTransportError(ctx, c, account, err, false)
	}
	return resp, nil
}

// applyCustomCodexHeaders keeps the selected identity independent of the
// process-wide identity enforcement used by OpenAI OAuth accounts.
func applyCustomCodexHeaders(headers http.Header, account *Account) {
	for _, key := range []string{"User-Agent", "originator", "version", "OpenAI-Beta", responsesLiteHeader} {
		var values []string
		for existing, current := range headers {
			if strings.EqualFold(existing, key) {
				values = append(values, current...)
				delete(headers, existing)
			}
		}
		if len(values) > 0 {
			headers[http.CanonicalHeaderKey(key)] = values
		}
	}
	version := NormalizeCodexClientVersion(headers.Get("version"))
	if version == "" && openai.IsCodexOfficialClientRequestStrict(headers.Get("User-Agent")) {
		version = NormalizeCodexClientVersion(openai.CodexUserAgentVersion(headers.Get("User-Agent")))
	}
	if version == "" {
		version = CodexCanonicalClientVersion()
	}
	headers.Set("version", version)
	if headers.Get("OpenAI-Beta") == "" {
		headers.Set("OpenAI-Beta", "responses=experimental")
	}
	identity := strings.TrimSpace(account.GetCredential(customCodexIdentityCredentialKey))
	switch identity {
	case customCodexIdentityCLI, customCodexIdentityDesktop:
		originator := "codex-tui"
		if identity == customCodexIdentityDesktop {
			originator = "Codex Desktop"
		}
		headers.Set("User-Agent", customCodexIdentityUserAgent(headers.Get("User-Agent"), originator, version))
		headers.Set("originator", originator)
	default:
		if headers.Get("User-Agent") == "" {
			headers.Set("User-Agent", openai.SetCodexUserAgentVersion(CodexCanonicalUserAgent(), version))
		}
		if headers.Get("originator") == "" {
			if originator, _, ok := openai.PairCodexClientIdentity(headers.Get("User-Agent")); ok {
				headers.Set("originator", originator)
			}
		}
	}
	if account.customResponsesVariant() == customResponsesVariantCodexLite {
		headers.Set(responsesLiteHeader, "true")
	} else {
		headers.Del(responsesLiteHeader)
	}
}

func customCodexIdentityUserAgent(clientUA, originator, version string) string {
	if _, pairedUA, ok := openai.PairCodexClientIdentity(clientUA); ok {
		ua := openai.SetCodexUserAgentVersion(pairedUA, version)
		if ua == "" {
			return originator + "/" + version + codexCLIUserAgentSuffix
		}
		ua = originator + ua[strings.IndexByte(ua, '/'):]
		if start := strings.LastIndexByte(ua, '('); start >= 0 {
			if separator := strings.IndexByte(ua[start:], ';'); separator > 0 {
				name := strings.TrimSpace(ua[start+1 : start+separator])
				if openai.IsCodexOfficialClientOriginator(name) {
					ua = ua[:start+1] + originator + ua[start+separator:]
				}
			}
		}
		return ua
	}
	return originator + "/" + version + codexCLIUserAgentSuffix
}

// customCodexTargetURL uses the Responses base because a custom Codex upstream
// is a wire-format variant of the same endpoint, not a separate protocol.
func (s *OpenAIGatewayService) customCodexTargetURL(account *Account) (string, error) {
	baseURL := strings.TrimSpace(account.GetCNProtocolBaseURL(APIProtocolResponses))
	if baseURL == "" {
		return "", fmt.Errorf("account %d has no responses base url for codex upstream", account.ID)
	}
	validatedURL, err := s.validateUpstreamBaseURL(baseURL)
	if err != nil {
		return "", fmt.Errorf("invalid responses base_url for codex upstream: %w", err)
	}
	return buildCustomCodexResponsesURL(validatedURL), nil
}

// buildCustomCodexResponsesURL appends /responses for dedicated Codex bases
// (such as .../backend-api/codex) and uses version-aware /v1/responses for
// standard bases (with or without /v1).
func buildCustomCodexResponsesURL(validatedURL string) string {
	if parsed, err := url.Parse(validatedURL); err == nil {
		path := strings.TrimRight(parsed.Path, "/")
		if strings.HasSuffix(path, "/codex") {
			return buildOpenAIEndpointURL(validatedURL, "/responses")
		}
	}
	return buildOpenAIEndpointURL(validatedURL, "/v1/responses")
}

func (s *OpenAIGatewayService) customGeminiTargetURL(account *Account, model string, stream bool) (string, error) {
	model = strings.TrimSpace(model)
	if model == "" {
		return "", fmt.Errorf("account %d gemini request missing model", account.ID)
	}
	baseURL := strings.TrimSpace(account.GetCNProtocolBaseURL(APIProtocolGemini))
	if baseURL == "" {
		return "", fmt.Errorf("account %d has no gemini base url", account.ID)
	}
	validatedURL, err := s.validateUpstreamBaseURL(baseURL)
	if err != nil {
		return "", fmt.Errorf("invalid gemini base_url: %w", err)
	}
	parsed, err := url.Parse(validatedURL)
	if err != nil {
		return "", fmt.Errorf("parse gemini base_url: %w", err)
	}
	path := strings.TrimRight(parsed.Path, "/")
	switch {
	case strings.HasSuffix(path, "/v1beta"):
	case strings.HasSuffix(path, "/v1"):
		path = strings.TrimSuffix(path, "/v1") + "/v1beta"
	default:
		path += "/v1beta"
	}
	action := ":generateContent"
	if stream {
		action = ":streamGenerateContent"
	}
	query := parsed.Query()
	if stream {
		query.Set("alt", "sse")
	} else {
		query.Del("alt")
	}
	parsed.RawQuery = query.Encode()
	parsed.Path = path + "/models/" + url.PathEscape(model) + action
	parsed.RawPath = ""
	parsed.Fragment = ""
	return parsed.String(), nil
}

// handleCustomRelayBufferedStreamingResponse consumes a Codex SSE response for
// a client that asked for a single JSON body. The terminal event carries the
// complete response, which the SDK's non-stream converter turns into the client
// protocol.
func (s *OpenAIGatewayService) handleCustomRelayBufferedStreamingResponse(
	ctx context.Context,
	resp *http.Response,
	c *gin.Context,
	clientFormat relay.Format,
	upstreamFormat relay.Format,
	originalModel string,
	billingModel string,
	upstreamModel string,
	originalRequest []byte,
	translatedRequest []byte,
	startTime time.Time,
) (*OpenAIForwardResult, error) {
	usage := customRelayStreamUsage{upstream: upstreamFormat}
	observer := upstreamResponseModelObserverFromContext(c)
	if observer == nil {
		observer = beginUpstreamResponseModelObservation(c)
	}
	var terminal []byte
	terminalType := ""
	accumulator := apicompat.NewBufferedResponseAccumulator()
	var terminalResponse *apicompat.ResponsesResponse
	var bufferedBytes int64
	responseTooLarge := false
	scanErr := s.scanCustomRelayStream(resp.Body, func(line []byte) bool {
		payload := customRelayJSONPayload(line)
		if payload == nil {
			return false
		}
		observeCustomRelayUpstreamModel(observer, upstreamFormat, payload)
		usage.observe(payload)
		bufferedBytes += int64(len(payload))
		if bufferedBytes > resolveUpstreamResponseReadLimit(s.cfg) {
			responseTooLarge = true
			return true
		}
		var event apicompat.ResponsesStreamEvent
		if json.Unmarshal(payload, &event) == nil {
			accumulator.ProcessEvent(&event)
		}
		switch eventType := gjson.GetBytes(payload, "type").String(); eventType {
		case "response.completed", "response.done", "response.incomplete", "response.failed", "error":
			terminal = bytes.Clone(payload)
			terminalType = eventType
			terminalResponse = event.Response
			return true
		}
		return false
	}, nil)
	result := &OpenAIForwardResult{
		RequestID:                     firstNonEmpty(resp.Header.Get("x-request-id"), resp.Header.Get("request-id")),
		UpstreamHeaders:               resp.Header,
		Usage:                         usage.usage,
		Model:                         originalModel,
		BillingModel:                  billingModel,
		UpstreamModel:                 upstreamModel,
		UpstreamResponseModel:         observedUpstreamResponseModel(c),
		UpstreamResponseModelConflict: observedUpstreamResponseModelConflict(c),
		UpstreamResponseServiceTier:   observedUpstreamResponseServiceTier(c),
		UpstreamEndpoint:              customRelayUpstreamEndpoint(upstreamFormat),
		Stream:                        false,
		Duration:                      time.Since(startTime),
	}
	if responseTooLarge {
		if clientFormat == relay.Messages {
			anthropicTooLargeError(c)
		} else {
			openAITooLargeError(c)
		}
		return result, ErrUpstreamResponseBodyTooLarge
	}
	if scanErr != nil {
		return result, fmt.Errorf("read relay upstream stream: %w", scanErr)
	}
	if len(terminal) == 0 {
		return result, fmt.Errorf("relay upstream stream ended without terminal event")
	}
	if terminalType == "response.failed" || terminalType == "error" {
		return result, fmt.Errorf("relay upstream response failed")
	}
	if terminalResponse != nil && accumulator.HasContent() {
		originalOutput, err := json.Marshal(terminalResponse.Output)
		if err != nil {
			return result, fmt.Errorf("serialize relay terminal output: %w", err)
		}
		accumulator.SupplementResponseOutput(terminalResponse)
		output, err := json.Marshal(terminalResponse.Output)
		if err != nil {
			return result, fmt.Errorf("serialize buffered relay output: %w", err)
		}
		if !bytes.Equal(originalOutput, output) {
			terminal, err = sjson.SetRawBytes(terminal, "response.output", output)
			if err != nil {
				return result, fmt.Errorf("restore buffered relay output: %w", err)
			}
		}
	}
	var state any
	clientBody := relay.ResponseNonStream(ctx, clientFormat, upstreamFormat, upstreamModel, originalRequest, translatedRequest, terminal, &state)
	if len(clientBody) == 0 {
		return result, fmt.Errorf("relay convert %s response to %s returned empty body", upstreamFormat, clientFormat)
	}
	clientBody = rewriteCustomRelayResponseModel(clientBody, originalModel)
	result.ResponseID = gjson.GetBytes(clientBody, "id").String()

	if s.responseHeaderFilter != nil {
		responseheaders.WriteFilteredHeaders(c.Writer.Header(), resp.Header, s.responseHeaderFilter)
	}
	c.Writer.Header().Set("Content-Type", "application/json")
	c.Writer.WriteHeader(http.StatusOK)
	if _, err := c.Writer.Write(clientBody); err != nil {
		result.ClientDisconnect = true
		return result, err
	}
	return result, nil
}

func (s *OpenAIGatewayService) handleCustomRelayNonStreamingResponse(
	ctx context.Context,
	resp *http.Response,
	c *gin.Context,
	clientFormat relay.Format,
	upstreamFormat relay.Format,
	originalModel string,
	billingModel string,
	upstreamModel string,
	originalRequest []byte,
	translatedRequest []byte,
	startTime time.Time,
) (*OpenAIForwardResult, error) {
	tooLarge := openAITooLargeError
	if clientFormat == relay.Messages {
		tooLarge = anthropicTooLargeError
	}
	upstreamBody, err := ReadUpstreamResponseBody(resp.Body, s.cfg, c, tooLarge)
	if err != nil {
		return nil, fmt.Errorf("read relay upstream response: %w", err)
	}
	observer := upstreamResponseModelObserverFromContext(c)
	if observer == nil {
		observer = beginUpstreamResponseModelObservation(c)
	}
	observeCustomRelayUpstreamModel(observer, upstreamFormat, upstreamBody)
	usage := customRelayResponseUsage(upstreamFormat, upstreamBody)
	result := &OpenAIForwardResult{
		RequestID:                     firstNonEmpty(resp.Header.Get("x-request-id"), resp.Header.Get("request-id")),
		UpstreamHeaders:               resp.Header,
		Usage:                         usage,
		Model:                         originalModel,
		BillingModel:                  billingModel,
		UpstreamModel:                 upstreamModel,
		UpstreamResponseModel:         observedUpstreamResponseModel(c),
		UpstreamResponseModelConflict: observedUpstreamResponseModelConflict(c),
		UpstreamResponseServiceTier:   observedUpstreamResponseServiceTier(c),
		UpstreamEndpoint:              customRelayUpstreamEndpoint(upstreamFormat),
		Stream:                        false,
		Duration:                      time.Since(startTime),
	}

	var state any
	clientBody := relay.ResponseNonStream(ctx, clientFormat, upstreamFormat, upstreamModel, originalRequest, translatedRequest, upstreamBody, &state)
	if len(clientBody) == 0 {
		return result, fmt.Errorf("relay convert %s response to %s returned empty body", upstreamFormat, clientFormat)
	}
	clientBody = rewriteCustomRelayResponseModel(clientBody, originalModel)
	result.ResponseID = gjson.GetBytes(clientBody, "id").String()

	if s.responseHeaderFilter != nil {
		responseheaders.WriteFilteredHeaders(c.Writer.Header(), resp.Header, s.responseHeaderFilter)
	}
	c.Writer.Header().Set("Content-Type", "application/json")
	c.Writer.WriteHeader(http.StatusOK)
	if _, err := c.Writer.Write(clientBody); err != nil {
		result.ClientDisconnect = true
		return result, err
	}
	return result, nil
}

func (s *OpenAIGatewayService) handleCustomRelayStreamingResponse(
	ctx context.Context,
	resp *http.Response,
	c *gin.Context,
	clientFormat relay.Format,
	upstreamFormat relay.Format,
	originalModel string,
	billingModel string,
	upstreamModel string,
	originalRequest []byte,
	translatedRequest []byte,
	startTime time.Time,
) (*OpenAIForwardResult, error) {
	flusher, ok := c.Writer.(http.Flusher)
	if !ok {
		return nil, errors.New("streaming not supported")
	}

	c.Writer.Header().Set("Content-Type", "text/event-stream")
	c.Writer.Header().Set("Cache-Control", "no-cache")
	c.Writer.Header().Set("Connection", "keep-alive")
	c.Writer.Header().Set("X-Accel-Buffering", "no")
	if v := resp.Header.Get("x-request-id"); v != "" {
		c.Writer.Header().Set("x-request-id", v)
	}
	c.Writer.WriteHeader(http.StatusOK)

	usage := customRelayStreamUsage{upstream: upstreamFormat}
	observer := upstreamResponseModelObserverFromContext(c)
	if observer == nil {
		observer = beginUpstreamResponseModelObservation(c)
	}
	var state any
	var firstTokenMs *int
	clientDisconnected := false
	sawBareDone := false
	sawTerminal := false
	upstreamFailed := false
	lastClientDataAt := time.Now()

	processLine := func(line []byte) bool {
		trimmed := bytes.TrimSpace(line)
		if len(trimmed) == 0 || bytes.HasPrefix(trimmed, []byte(":")) {
			return false
		}
		if bytes.Equal(trimmed, []byte("[DONE]")) {
			sawBareDone = true
		}
		if bytes.HasPrefix(trimmed, []byte("data:")) {
			trimmed = bytes.TrimSpace(trimmed[len("data:"):])
		}
		if bytes.Equal(trimmed, []byte("[DONE]")) {
			if upstreamFormat == relay.Responses || upstreamFormat == relay.ResponsesCodex {
				return false
			}
			sawTerminal = true
		}
		if payload := customRelayJSONPayload(line); payload != nil {
			observeCustomRelayUpstreamModel(observer, upstreamFormat, payload)
			switch gjson.GetBytes(payload, "type").String() {
			case "response.completed", "response.done", "response.incomplete", "message_stop":
				sawTerminal = true
			case "response.failed", "error":
				sawTerminal = true
				upstreamFailed = true
			}
		}
		elapsed := int(time.Since(startTime).Milliseconds())
		usage.observe(line)
		chunks := relay.ResponseStream(ctx, clientFormat, upstreamFormat, upstreamModel, originalRequest, translatedRequest, line, &state)
		if clientDisconnected {
			return sawTerminal
		}
		for _, chunk := range chunks {
			if len(chunk) == 0 {
				continue
			}
			chunk = rewriteCustomRelayResponseModel(chunk, originalModel)
			if firstTokenMs == nil {
				firstTokenMs = &elapsed
			}
			if err := writeCustomRelayStreamChunk(c.Writer, clientFormat, chunk); err != nil {
				clientDisconnected = true
				break
			}
			lastClientDataAt = time.Now()
		}
		if !clientDisconnected {
			flusher.Flush()
		}
		return sawTerminal
	}

	keepaliveInterval := time.Duration(0)
	if s.cfg != nil && s.cfg.Gateway.StreamKeepaliveInterval > 0 {
		keepaliveInterval = time.Duration(s.cfg.Gateway.StreamKeepaliveInterval) * time.Second
	}

	scanErr := s.scanCustomRelayStream(resp.Body, processLine, func() {
		if clientDisconnected || time.Since(lastClientDataAt) < keepaliveInterval {
			return
		}
		if _, err := c.Writer.WriteString(":\n\n"); err != nil {
			clientDisconnected = true
			return
		}
		flusher.Flush()
		lastClientDataAt = time.Now()
	})

	result := &OpenAIForwardResult{
		RequestID:                     firstNonEmpty(resp.Header.Get("x-request-id"), resp.Header.Get("request-id")),
		UpstreamHeaders:               resp.Header,
		Usage:                         usage.usage,
		Model:                         originalModel,
		BillingModel:                  billingModel,
		UpstreamModel:                 upstreamModel,
		UpstreamResponseModel:         observedUpstreamResponseModel(c),
		UpstreamResponseModelConflict: observedUpstreamResponseModelConflict(c),
		UpstreamResponseServiceTier:   observedUpstreamResponseServiceTier(c),
		UpstreamEndpoint:              customRelayUpstreamEndpoint(upstreamFormat),
		Stream:                        true,
		Duration:                      time.Since(startTime),
		FirstTokenMs:                  firstTokenMs,
		ClientDisconnect:              clientDisconnected,
	}
	if scanErr != nil {
		return result, fmt.Errorf("read relay upstream stream: %w", scanErr)
	}
	if upstreamFailed {
		return result, errors.New("relay upstream response failed")
	}
	if !sawTerminal && upstreamFormat != relay.Gemini {
		return result, errors.New("relay upstream stream ended without terminal event")
	}
	// Gemini SSE ends the body without an explicit [DONE]; its translators
	// finalize finish reasons / message_stop on that sentinel. Other upstreams
	// emit their own terminal events, so only Gemini needs the extra sentinel.
	// Skip it if the upstream already sent a bare one, which would otherwise
	// duplicate Claude's message_stop.
	if !clientDisconnected && upstreamFormat == relay.Gemini && !sawBareDone {
		for _, chunk := range relay.ResponseStream(ctx, clientFormat, upstreamFormat, upstreamModel, originalRequest, translatedRequest, []byte("[DONE]"), &state) {
			if len(chunk) == 0 {
				continue
			}
			chunk = rewriteCustomRelayResponseModel(chunk, originalModel)
			if err := writeCustomRelayStreamChunk(c.Writer, clientFormat, chunk); err != nil {
				clientDisconnected = true
				result.ClientDisconnect = true
				break
			}
		}
		if !clientDisconnected {
			flusher.Flush()
		}
	}
	if !clientDisconnected && clientFormat == relay.ChatCompletions {
		if _, err := c.Writer.WriteString("data: [DONE]\n\n"); err != nil {
			result.ClientDisconnect = true
			return result, nil
		}
		flusher.Flush()
	}
	result.Duration = time.Since(startTime)
	return result, nil
}

type customRelayActivityReader struct {
	reader     io.Reader
	lastReadAt atomic.Int64
}

func (r *customRelayActivityReader) Read(p []byte) (int, error) {
	n, err := r.reader.Read(p)
	if n > 0 {
		r.lastReadAt.Store(time.Now().UnixNano())
	}
	return n, err
}

// scanCustomRelayStream also serves buffered clients, which must time out
// without writing SSE keepalives into their JSON response.
func (s *OpenAIGatewayService) scanCustomRelayStream(body io.ReadCloser, processLine func([]byte) bool, keepalive func()) error {
	maxLineSize := defaultMaxLineSize
	streamInterval := time.Duration(0)
	keepaliveInterval := time.Duration(0)
	if s.cfg != nil {
		if s.cfg.Gateway.MaxLineSize > 0 {
			maxLineSize = s.cfg.Gateway.MaxLineSize
		}
		streamInterval = time.Duration(s.cfg.Gateway.StreamDataIntervalTimeout) * time.Second
		keepaliveInterval = time.Duration(s.cfg.Gateway.StreamKeepaliveInterval) * time.Second
	}
	reader := &customRelayActivityReader{reader: body}
	reader.lastReadAt.Store(time.Now().UnixNano())
	scanner := bufio.NewScanner(reader)
	scanner.Buffer(make([]byte, min(64*1024, maxLineSize)), maxLineSize)
	type scanEvent struct {
		line []byte
		err  error
	}
	events := make(chan scanEvent, 16)
	done := make(chan struct{})
	defer func() {
		close(done)
		_ = body.Close()
	}()
	go func() {
		defer close(events)
		for scanner.Scan() {
			select {
			case events <- scanEvent{line: bytes.Clone(scanner.Bytes())}:
			case <-done:
				return
			}
		}
		if err := scanner.Err(); err != nil {
			select {
			case events <- scanEvent{err: err}:
			case <-done:
			}
		}
	}()
	var intervalCh <-chan time.Time
	var intervalTimer *time.Timer
	if streamInterval > 0 {
		intervalTimer = time.NewTimer(streamInterval)
		defer intervalTimer.Stop()
		intervalCh = intervalTimer.C
	}
	var keepaliveCh <-chan time.Time
	if keepalive != nil && keepaliveInterval > 0 {
		ticker := time.NewTicker(keepaliveInterval)
		defer ticker.Stop()
		keepaliveCh = ticker.C
	}
	for {
		select {
		case event, ok := <-events:
			if !ok {
				return nil
			}
			if event.err != nil {
				return event.err
			}
			if processLine(event.line) {
				return nil
			}
		case <-intervalCh:
			idle := time.Since(time.Unix(0, reader.lastReadAt.Load()))
			if idle >= streamInterval {
				return fmt.Errorf("relay stream data interval timeout after %s", streamInterval)
			}
			intervalTimer.Reset(streamInterval - idle)
		case <-keepaliveCh:
			keepalive()
		}
	}
}

func writeCustomRelayStreamChunk(w gin.ResponseWriter, clientFormat relay.Format, chunk []byte) error {
	if clientFormat != relay.ChatCompletions {
		if _, err := w.Write(chunk); err != nil {
			return err
		}
		if bytes.HasSuffix(chunk, []byte("\n\n")) || bytes.HasSuffix(chunk, []byte("\r\n\r\n")) {
			return nil
		}
		suffix := "\n\n"
		if bytes.HasSuffix(chunk, []byte("\r\n")) {
			suffix = "\r\n"
		} else if bytes.HasSuffix(chunk, []byte("\n")) {
			suffix = "\n"
		}
		_, err := w.WriteString(suffix)
		return err
	}
	trimmed := bytes.TrimSpace(chunk)
	if bytes.Equal(trimmed, []byte("[DONE]")) || bytes.Equal(trimmed, []byte("data: [DONE]")) {
		return nil
	}
	if bytes.HasPrefix(trimmed, []byte("data:")) {
		_, err := w.Write(trimmed)
		if err == nil {
			_, err = w.WriteString("\n\n")
		}
		return err
	}
	if _, err := w.WriteString("data: "); err != nil {
		return err
	}
	if _, err := w.Write(chunk); err != nil {
		return err
	}
	_, err := w.WriteString("\n\n")
	return err
}

func customRelayResponseUsage(upstreamFormat relay.Format, body []byte) OpenAIUsage {
	switch upstreamFormat {
	case relay.ChatCompletions, relay.Responses, relay.ResponsesCodex:
		if usage, ok := extractOpenAIUsageFromJSONBytes(body); ok {
			return usage
		}
	case relay.Messages:
		if usage := parseClaudeUsageFromResponseBody(body); usage != nil {
			return claudeUsageToOpenAIUsage(usage)
		}
	case relay.Gemini:
		if usage := extractGeminiUsage(body); usage != nil {
			return claudeUsageToOpenAIUsage(usage)
		}
	}
	return OpenAIUsage{}
}

type customRelayStreamUsage struct {
	upstream relay.Format
	usage    OpenAIUsage
	claude   ClaudeUsage
}

func (u *customRelayStreamUsage) observe(line []byte) {
	trimmed := bytes.TrimSpace(line)
	if len(trimmed) == 0 {
		return
	}
	if bytes.HasPrefix(trimmed, []byte("data:")) {
		trimmed = bytes.TrimSpace(trimmed[len("data:"):])
	}
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("[DONE]")) {
		return
	}

	switch u.upstream {
	case relay.ChatCompletions:
		if usage := extractCCStreamUsage(string(trimmed)); usage != nil {
			u.usage = *usage
		}
	case relay.Messages:
		parseSSEUsagePassthrough(string(trimmed), &u.claude)
		u.usage = claudeUsageToOpenAIUsage(&u.claude)
	case relay.Responses, relay.ResponsesCodex:
		switch gjson.GetBytes(trimmed, "type").String() {
		case "response.completed", "response.done", "response.incomplete", "response.failed":
			if usage, ok := extractOpenAIUsageFromJSONBytes(trimmed); ok {
				u.usage = usage
			}
		}
	case relay.Gemini:
		if usage := extractGeminiUsage(trimmed); usage != nil {
			u.usage = claudeUsageToOpenAIUsage(usage)
		}
	}
}

func customRelayUpstreamEndpoint(upstreamFormat relay.Format) string {
	switch upstreamFormat {
	case relay.ChatCompletions:
		return "/v1/chat/completions"
	case relay.Responses, relay.ResponsesCodex:
		return openAIResponsesUpstreamEndpoint
	case relay.Messages:
		return "/v1/messages"
	case relay.Gemini:
		return "/v1beta/models"
	default:
		return ""
	}
}
