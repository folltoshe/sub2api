// Package relay exposes protocol translation between the API formats used by
// upstream accounts. The conversions come from the CLIProxyAPI translator SDK;
// this package only maps sub2api's formats onto that registry.
package relay

import (
	sdktranslator "github.com/router-for-me/CLIProxyAPI/v8/sdk/translator"
	"github.com/router-for-me/CLIProxyAPI/v8/sdk/translator/builtin"
)

// Format identifies an API schema accepted by the translator registry.
type Format string

const (
	// ChatCompletions is the OpenAI Chat Completions schema.
	ChatCompletions Format = Format(sdktranslator.FormatOpenAI)
	// Responses is the standard OpenAI Responses schema.
	Responses Format = Format(sdktranslator.FormatOpenAIResponse)
	// ResponsesCodex is the Codex Responses backend schema. Codex lite shaping
	// is selected by the outbound request headers and model catalog, not here.
	ResponsesCodex Format = Format(sdktranslator.FormatCodex)
	// Messages is the Anthropic Messages schema.
	Messages Format = Format(sdktranslator.FormatClaude)
	// Gemini is the Gemini v1beta schema.
	Gemini Format = Format(sdktranslator.FormatGemini)
)

// registry holds every translator shipped by the CLIProxyAPI SDK.
var registry = builtin.Registry()

// sdkFormat converts a relay format to the SDK representation.
func sdkFormat(format Format) sdktranslator.Format {
	return sdktranslator.FromString(string(format))
}
