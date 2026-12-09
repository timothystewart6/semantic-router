package extproc

import (
	"context"
	"encoding/json"
	"net/http"
	"testing"
	"time"

	typev3 "github.com/envoyproxy/go-control-plane/envoy/type/v3"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/fallback"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

// These tests pin the 2026-12-09 protected-continuation policy revision:
// accuracy_active_tool_continuation joined the shared pool's HTTP-429-only
// overflow, replacing the #295 fallback disable. The guards the disable stood
// for must hold on the enabled path: no replay after stream commitment, the
// tool loop travels as portable history without duplicate execution, budgets
// survive the move, and session protection re-binds to the candidate that
// answered.

// sharedPool429Policy mirrors the deployed router-wide overflow policy:
// enabled, three attempts, HTTP 429 only, 960s total and 900s per attempt.
func sharedPool429Policy() fallback.FallbackPolicy {
	policy := fallback.FallbackPolicy{
		Version:               1,
		MaxAttempts:           3,
		TotalTimeout:          960 * time.Second,
		PerAttemptTimeout:     900 * time.Second,
		RetryableStatusCodes:  []int{429},
		CircuitBreaker:        fallback.DefaultCircuitBreakerConfig(),
	}
	policy.SetExplicitEnabled(true)
	return policy
}

// protectedContinuationContext builds a request the way the deployed config
// routes an in-flight protected tool loop: decision
// accuracy_active_tool_continuation carries the explicit shared-pool overflow
// override (enabled, [429]-only) over the router-wide policy.
func protectedContinuationContext() *RequestContext {
	enabled := true
	ctx := testFallbackRequestContext("model-primary", []string{"model-primary", "model-fallback-1"})
	ctx.VSRSelectedDecisionName = "accuracy_active_tool_continuation"
	ctx.VSRSelectedDecision = &config.Decision{
		Name:      "accuracy_active_tool_continuation",
		ModelRefs: ctx.VSREligibleModelRefs,
		Fallback: &fallback.FallbackOverride{
			Enabled:              &enabled,
			MaxAttempts:          3,
			TotalTimeout:         960 * time.Second,
			PerAttemptTimeout:    900 * time.Second,
			RetryableStatusCodes: []int{429},
		},
	}
	ctx.UpstreamStatusCode = http.StatusTooManyRequests
	return ctx
}

const continuationCandidateAnswer = `{"id":"chatcmpl-cont-1","object":"chat.completion","created":1,"model":"model-fallback-1",
	"choices":[{"index":0,"message":{"role":"assistant","content":"tool chain continues"},"finish_reason":"stop"}],
	"usage":{"prompt_tokens":20,"completion_tokens":4,"total_tokens":24}}`

// A protected continuation refused 429 at prepare (nothing committed) overflows
// onto the shared pool, and the terminal accounting separates the discarded
// refusal from the candidate's billable answer.
func TestProtectedContinuationOverflowsThe429RefusalOntoTheSharedPool(t *testing.T) {
	router, _ := setupFallbackTestRouter(t, sharedPool429Policy())
	ctx := protectedContinuationContext()

	calls := 0
	router.fallbackCaller = func(callCtx context.Context, model string, body []byte, hdrs map[string]string) ([]byte, int, error) {
		calls++
		require.Equal(t, "model-fallback-1", model)
		return []byte(continuationCandidateAnswer), http.StatusOK, nil
	}

	resp := router.handleUpstreamTransportError(
		[]byte(`{"error":{"message":"server overloaded","type":"server_overloaded"}}`), ctx)
	require.NotNil(t, resp)
	imm := resp.GetImmediateResponse()
	require.NotNil(t, imm)
	require.Equal(t, typev3.StatusCode_OK, imm.GetStatus().GetCode())
	require.Equal(t, 1, calls)

	require.NotNil(t, ctx.FallbackRecord)
	require.Equal(t, "succeeded", ctx.FallbackRecord.FinalStatus)
	require.Equal(t, "model-fallback-1", ctx.FallbackRecord.SelectedModel)
	require.Len(t, ctx.FallbackRecord.Attempts, 2)
	require.True(t, ctx.FallbackRecord.Attempts[0].Discarded)
	require.Equal(t, http.StatusTooManyRequests, ctx.FallbackRecord.Attempts[0].StatusCode)
	require.Equal(t, fallback.TriggerClassRateLimit, ctx.FallbackRecord.Attempts[0].TriggerClass)
	require.False(t, ctx.FallbackRecord.Attempts[1].Discarded)
	require.Equal(t, 24, ctx.FallbackRecord.UsageSummary.BillableTotalTokens)
	require.Equal(t, 0, ctx.FallbackRecord.UsageSummary.DiscardedTotalTokens)

	require.Equal(t, "model-fallback-1", ctx.VSRSelectedModel)
	require.Equal(t, headers.ResponsePathFallback, ctx.ResponsePath)
	require.Equal(t, http.StatusOK, ctx.UpstreamStatusCode)
	require.Contains(t, string(imm.GetBody()), "tool chain continues")
}

// The overflow is 429-only: a status outside the allowlist is never rerouted,
// so enabling the decision's fallback cannot widen the trigger surface.
func TestProtectedContinuationOverflowsOnlyOn429(t *testing.T) {
	router, _ := setupFallbackTestRouter(t, sharedPool429Policy())
	ctx := protectedContinuationContext()
	ctx.UpstreamStatusCode = http.StatusBadGateway

	calls := 0
	router.fallbackCaller = func(callCtx context.Context, model string, body []byte, hdrs map[string]string) ([]byte, int, error) {
		calls++
		return []byte(continuationCandidateAnswer), http.StatusOK, nil
	}

	resp := router.handleUpstreamTransportError([]byte("upstream 502"), ctx)
	require.Zero(t, calls, "a status outside the [429] allowlist must not overflow")
	require.NotNil(t, ctx.FallbackRecord)
	require.Equal(t, "non_retryable", ctx.FallbackRecord.FinalStatus)
	if resp != nil {
		require.Nil(t, resp.GetImmediateResponse(), "the client must get the translated upstream error, not a rerouted answer")
	}
	require.Equal(t, "model-primary", ctx.VSRSelectedModel)
	require.NotEqual(t, headers.ResponsePathFallback, ctx.ResponsePath)
}

// A streaming continuation that already emitted tokens keeps its answer: the
// 429 refusal handling never replays onto a candidate once committed.
func TestProtectedContinuationNeverOverflowsAfterStreamCommitment(t *testing.T) {
	router, _ := setupFallbackTestRouter(t, sharedPool429Policy())
	ctx := protectedContinuationContext()
	ctx.IsStreamingResponse = true
	ctx.TTFTRecorded = true

	calls := 0
	router.fallbackCaller = func(callCtx context.Context, model string, body []byte, hdrs map[string]string) ([]byte, int, error) {
		calls++
		return []byte(continuationCandidateAnswer), http.StatusOK, nil
	}

	resp := router.handleUpstreamTransportError([]byte("upstream 429"), ctx)
	require.Zero(t, calls, "fallbackCaller must NOT be invoked once stream tokens reached the client")
	require.NotNil(t, resp)
	require.Nil(t, resp.GetImmediateResponse(), "must not replace an in-flight streamed answer")
	require.NotNil(t, ctx.FallbackRecord)
	require.Equal(t, "committed_failure", ctx.FallbackRecord.FinalStatus)
}

// The tool loop crosses to the candidate as portable history: definitions, the
// assistant's call, and the client-run tool result all arrive, the output budget
// travels with them, and the candidate is called exactly once, so nothing runs
// twice.
func TestProtectedContinuationResendsTheWholeToolLoopWithoutDuplicateExecution(t *testing.T) {
	router, _ := setupFallbackTestRouter(t, sharedPool429Policy())
	ctx := protectedContinuationContext()
	maxOutput := int64(512)
	ctx.SemanticRequest.Sampling = llmprotocol.Sampling{MaxOutputTokens: &maxOutput}
	ctx.SemanticRequest.Messages = append(ctx.SemanticRequest.Messages,
		llmprotocol.Message{Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{{
			Kind: llmprotocol.ContentToolCall, ToolCall: &llmprotocol.ToolCall{ID: "call_1", Name: "debit", Arguments: `{"amount": 10}`},
		}}},
		llmprotocol.Message{Role: llmprotocol.RoleTool, Content: []llmprotocol.Content{{
			Kind: llmprotocol.ContentToolResult, ToolResult: &llmprotocol.ToolResult{CallID: "call_1", Content: []llmprotocol.Content{{
				Kind: llmprotocol.ContentText, Text: `{"transaction_id": "tx_123", "status": "debited"}`,
			}}},
		}}},
	)
	ctx.SemanticRequest.Tools = []llmprotocol.Tool{{Name: "debit", InputSchema: json.RawMessage(`{"type":"object"}`)}}

	calls := 0
	var candidateBody []byte
	router.fallbackCaller = func(callCtx context.Context, model string, body []byte, hdrs map[string]string) ([]byte, int, error) {
		calls++
		candidateBody = append([]byte(nil), body...)
		return []byte(continuationCandidateAnswer), http.StatusOK, nil
	}

	resp := router.handleUpstreamTransportError([]byte("upstream 429"), ctx)
	require.Equal(t, 1, calls, "the candidate must be called exactly once")
	require.NotNil(t, resp)
	require.NotNil(t, resp.GetImmediateResponse())
	require.Equal(t, typev3.StatusCode_OK, resp.GetImmediateResponse().GetStatus().GetCode())

	wire := string(candidateBody)
	require.Contains(t, wire, "debit", "the tool definition must travel to the candidate")
	require.Contains(t, wire, "call_1", "the assistant tool call must travel to the candidate")
	require.Contains(t, wire, "tx_123", "the client-run tool result must travel to the candidate")
	require.Contains(t, wire, "Explain quantum computing", "the full conversation history must travel to the candidate")
	require.Contains(t, wire, "512", "the output budget must travel to the candidate")
}

// The next turn's continuity protection follows the model whose prompt cache
// can serve it: session ownership moves from the refused primary to the
// candidate that answered.
func TestProtectedContinuationRebindsSessionProtectionToTheServedCandidate(t *testing.T) {
	sessiontelemetry.ResetRouterSessionMemoryForTesting()
	t.Cleanup(sessiontelemetry.ResetRouterSessionMemoryForTesting)
	sessiontelemetry.ResetLastModelForTesting()
	t.Cleanup(sessiontelemetry.ResetLastModelForTesting)

	sessiontelemetry.RecordSessionDecision(sessiontelemetry.SessionDecisionParams{
		SessionID:      "sess-protected-cont",
		SelectedModel:  "model-primary",
		DecisionName:   "accuracy_active_tool_continuation",
		ActiveToolLoop: true,
		Timestamp:      time.Now(),
	})

	router, _ := setupFallbackTestRouter(t, sharedPool429Policy())
	ctx := protectedContinuationContext()
	ctx.SessionID = "sess-protected-cont"
	ctx.committedSessionDecision = &sessiontelemetry.SessionDecisionParams{
		SessionID:     "sess-protected-cont",
		SelectedModel: "model-primary",
	}

	router.fallbackCaller = func(callCtx context.Context, model string, body []byte, hdrs map[string]string) ([]byte, int, error) {
		return []byte(continuationCandidateAnswer), http.StatusOK, nil
	}

	resp := router.handleUpstreamTransportError([]byte("upstream 429"), ctx)
	require.NotNil(t, resp)
	require.NotNil(t, resp.GetImmediateResponse())

	snapshot, ok := sessiontelemetry.GetRouterSessionSnapshot("sess-protected-cont", time.Now())
	require.True(t, ok)
	require.Equal(t, "model-fallback-1", snapshot.CurrentModel,
		"the next continuation must be held on the model whose cache holds the loop")
	last, ok := sessiontelemetry.GetLastModel("sess-protected-cont")
	require.True(t, ok)
	require.Equal(t, "model-fallback-1", last)
}
