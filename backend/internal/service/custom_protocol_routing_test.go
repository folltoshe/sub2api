//go:build unit

package service

import (
	"testing"

	"github.com/stretchr/testify/require"
)

func TestCustomProtocolRoutingPrefersConfiguredInboundWithoutMatchingRules(t *testing.T) {
	for _, ruleCase := range []struct {
		name  string
		rules any
	}{
		{name: "no rules"},
		{name: "empty rules", rules: []any{}},
		{name: "unmatched rules", rules: []any{map[string]any{"pattern": "other-*", "protocol": APIProtocolGemini}}},
	} {
		t.Run(ruleCase.name, func(t *testing.T) {
			account := &Account{
				Platform: PlatformCustom,
				Type:     AccountTypeAPIKey,
				Credentials: map[string]any{
					"api_protocol": APIProtocolAdaptive,
					"api_base_urls": map[string]any{
						APIProtocolChatCompletions: "https://chat.example/v1",
						APIProtocolResponses:       "https://responses.example/v1",
						APIProtocolAnthropic:       "https://anthropic.example",
						APIProtocolGemini:          "https://gemini.example",
					},
				},
			}
			if ruleCase.rules != nil {
				account.Credentials[protocolRulesCredentialKey] = ruleCase.rules
			}
			for _, inbound := range []string{APIProtocolChatCompletions, APIProtocolResponses, APIProtocolAnthropic, APIProtocolGemini} {
				require.Equal(t, inbound, resolveUpstreamProtocol(account, inbound, "test-model", nil))
			}
			require.Equal(t, APIProtocolChatCompletions, resolveUpstreamProtocol(account, "", "test-model", nil))
		})
	}
}

func TestCustomProtocolRoutingSkipsRuleProtocolsWithoutEndpoints(t *testing.T) {
	for _, tc := range []struct {
		name      string
		protocols []string
		inbound   string
		want      string
	}{
		{
			name:      "missing preferred endpoint",
			protocols: []string{APIProtocolAnthropic, APIProtocolResponses},
			inbound:   APIProtocolChatCompletions,
			want:      APIProtocolResponses,
		},
		{
			name:      "configured endpoint outside rule stays excluded",
			protocols: []string{APIProtocolAnthropic, APIProtocolResponses},
			inbound:   APIProtocolGemini,
			want:      APIProtocolResponses,
		},
		{
			name:      "no usable rule protocols falls back to configured inbound",
			protocols: []string{APIProtocolAnthropic},
			inbound:   APIProtocolGemini,
			want:      APIProtocolGemini,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			account := &Account{
				Platform: PlatformCustom,
				Type:     AccountTypeAPIKey,
				Credentials: map[string]any{
					"api_protocol": APIProtocolAdaptive,
					"api_base_urls": map[string]any{
						APIProtocolResponses: "https://responses.example/v1",
						APIProtocolGemini:    "https://gemini.example",
					},
					protocolRulesCredentialKey: []any{map[string]any{
						"pattern":   "*",
						"protocols": tc.protocols,
					}},
				},
			}
			require.Equal(t, tc.want, resolveUpstreamProtocol(account, tc.inbound, "test-model", nil))
		})
	}
}

func TestCustomProtocolRoutingDefaultRulesAndClear(t *testing.T) {
	newAccount := func(rules any) *Account {
		creds := map[string]any{
			"api_protocol": APIProtocolAdaptive,
			"base_url":     "https://relay.example",
		}
		if rules != nil {
			creds[protocolRulesCredentialKey] = rules
		}
		return &Account{
			Platform:    PlatformCustom,
			Type:        AccountTypeAPIKey,
			Credentials: creds,
		}
	}

	t.Run("default built-in table routes gpt/claude/gemini", func(t *testing.T) {
		account := newAccount(nil)
		// gpt-*: Responses preferred, Chat Completions passes through
		require.Equal(t, APIProtocolResponses, resolveUpstreamProtocol(account, APIProtocolResponses, "gpt-5", nil))
		require.Equal(t, APIProtocolChatCompletions, resolveUpstreamProtocol(account, APIProtocolChatCompletions, "gpt-5", nil))
		require.Equal(t, APIProtocolResponses, resolveUpstreamProtocol(account, APIProtocolAnthropic, "gpt-5", nil))
		// claude-*: Anthropic Messages
		require.Equal(t, APIProtocolAnthropic, resolveUpstreamProtocol(account, APIProtocolResponses, "claude-sonnet-4", nil))
		require.Equal(t, APIProtocolAnthropic, resolveUpstreamProtocol(account, APIProtocolChatCompletions, "claude-sonnet-4", nil))
		// gemini-*: Gemini v1beta
		require.Equal(t, APIProtocolGemini, resolveUpstreamProtocol(account, APIProtocolResponses, "gemini-2.5-pro", nil))
		require.Equal(t, APIProtocolGemini, resolveUpstreamProtocol(account, APIProtocolChatCompletions, "gemini-2.5-pro", nil))
	})

	t.Run("explicitly cleared rules bypass built-in defaults", func(t *testing.T) {
		account := newAccount([]any{})
		require.Equal(t, APIProtocolAnthropic, resolveUpstreamProtocol(account, APIProtocolAnthropic, "gpt-5", nil))
		require.Equal(t, APIProtocolResponses, resolveUpstreamProtocol(account, APIProtocolResponses, "claude-sonnet-4", nil))
		require.Equal(t, APIProtocolChatCompletions, resolveUpstreamProtocol(account, APIProtocolChatCompletions, "gemini-2.5-pro", nil))
	})

	t.Run("built-in defaults skip protocols without configured endpoints", func(t *testing.T) {
		account := &Account{
			Platform: PlatformCustom,
			Type:     AccountTypeAPIKey,
			Credentials: map[string]any{
				"api_protocol": APIProtocolAdaptive,
				"api_base_urls": map[string]any{
					APIProtocolChatCompletions: "https://chat.example/v1",
				},
			},
		}
		require.Equal(t, APIProtocolChatCompletions, resolveUpstreamProtocol(account, APIProtocolResponses, "gpt-5", nil))
		require.Equal(t, APIProtocolChatCompletions, resolveUpstreamProtocol(account, APIProtocolAnthropic, "claude-sonnet-4", nil))
	})
}

func TestAccountTestService_CustomPinnedResponsesProbesConfiguredEndpoint(t *testing.T) {
	for _, tc := range []struct {
		name        string
		credentials map[string]any
	}{
		{name: "base url", credentials: map[string]any{"base_url": "https://responses.example/v1"}},
		{name: "protocol base url", credentials: map[string]any{
			"api_base_urls": map[string]any{APIProtocolResponses: "https://responses.example/v1"},
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			account := &Account{
				ID:          811,
				Platform:    PlatformCustom,
				Type:        AccountTypeAPIKey,
				Status:      StatusActive,
				Concurrency: 1,
				Credentials: tc.credentials,
			}
			account.Credentials["api_key"] = "test-api-key"
			account.Credentials["api_protocol"] = APIProtocolResponses
			svc, upstream := adaptiveCNAccountTestService(account, adaptiveCNResponsesTestResponse())
			c, recorder := newTestContext()

			err := svc.TestAccountConnection(c, account.ID, "test-model", "hi", AccountTestModeDefault)

			require.NoError(t, err)
			require.Len(t, upstream.requests, 1)
			require.Equal(t, "https://responses.example/v1/responses", upstream.requests[0].URL.String())
			require.Equal(t, "Bearer test-api-key", upstream.requests[0].Header.Get("Authorization"))
			require.Contains(t, recorder.Body.String(), `"type":"test_complete"`)
		})
	}
}
