// Package analyzestub implements the local demo and test Analyze endpoint.
package analyzestub

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"time"

	"github.com/santhosh-tekuri/jsonschema/v6"

	"github.com/sunnakh/huquqim-app/api/internal/analyze"
	"github.com/sunnakh/huquqim-app/api/internal/engine"
	"github.com/sunnakh/huquqim-app/api/internal/release"
	"github.com/sunnakh/huquqim-app/api/internal/wire"
)

type Options struct {
	Token, Failure string
	Delay          time.Duration
	// GenerateSchema enables /internal/v1/generate; Corpus enables retrieval candidates.
	GenerateSchema string
	Corpus         []CorpusEntry
}

func New(schemaPath string, options Options) (http.Handler, error) {
	request, response, err := analyze.LoadV1Schemas(schemaPath)
	if err != nil {
		return nil, err
	}
	mux := http.NewServeMux()
	if options.GenerateSchema != "" {
		handler, err := generateHandler(options.GenerateSchema, options)
		if err != nil {
			return nil, err
		}
		mux.HandleFunc("POST /internal/v1/generate", handler)
	}
	mux.HandleFunc("POST /internal/v1/analyze", func(w http.ResponseWriter, r *http.Request) {
		if !authorized(w, r, options) {
			return
		}
		raw, err := readBody(w, r, 64*1024)
		var input analyze.WireRequest
		doc, decodeErr := release.DecodeJSON(raw)
		if err != nil || decodeErr != nil || wire.Match(request, doc) != nil || json.Unmarshal(raw, &input) != nil {
			w.WriteHeader(http.StatusUnprocessableEntity)
			return
		}
		result, _ := (analyze.KeywordAnalyzer{}).Analyze(r.Context(), analyze.In{Question: input.Question})
		out := wireResponse(input, result)
		if result.Journey == "" {
			out.Candidates = append(out.Candidates, candidates(options.Corpus, input.Question)...)
		}
		writeValid(w, response, out)
	})
	return mux, nil
}

// authorized applies the token, delay and failure options shared by both endpoints.
func authorized(w http.ResponseWriter, r *http.Request, options Options) bool {
	if options.Token != "" && r.Header.Get("Authorization") != "Bearer "+options.Token {
		w.WriteHeader(http.StatusUnauthorized)
		return false
	}
	timer := time.NewTimer(options.Delay)
	defer timer.Stop()
	select {
	case <-r.Context().Done():
		return false
	case <-timer.C:
	}
	switch options.Failure {
	case "500":
		w.WriteHeader(http.StatusInternalServerError)
		return false
	case "invalid-json":
		_, _ = io.WriteString(w, "{")
		return false
	}
	return true
}

func readBody(w http.ResponseWriter, r *http.Request, limit int64) ([]byte, error) {
	return io.ReadAll(http.MaxBytesReader(w, r.Body, limit))
}

func writeValid(w http.ResponseWriter, schema *jsonschema.Schema, body any) {
	payload, err := json.Marshal(body)
	doc, decodeErr := release.DecodeJSON(payload)
	if err != nil || decodeErr != nil || wire.Match(schema, doc) != nil {
		w.WriteHeader(http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_, _ = w.Write(payload)
}

func wireResponse(in analyze.WireRequest, result engine.Proposals) analyze.WireResponse {
	journey := result.Journey
	if journey == "" {
		journey = "other"
	}
	out := analyze.WireResponse{RequestID: in.RequestID, ReleaseID: in.ReleaseID,
		RetrievalRevision: "demo-stub-v1", Journey: journey, Domain: journey,
		Mentions: []analyze.Mention{}, Candidates: []analyze.Candidate{}}
	var year, month *engine.Proposal
	for i, proposal := range result.Facts {
		switch proposal.Field {
		case "payment_status", "seller_type", "defect_reported":
			out.Mentions = append(out.Mentions, analyze.Mention{WireFact: analyze.WireFact{
				Field: proposal.Field, Value: proposal.Value}, Start: proposal.Start, End: proposal.End})
		case "payment_year":
			year = &result.Facts[i]
		case "payment_month":
			month = &result.Facts[i]
		}
	}
	if year != nil && month != nil {
		var y, m int
		if json.Unmarshal(year.Value, &y) == nil && json.Unmarshal(month.Value, &m) == nil {
			out.Mentions = append(out.Mentions, analyze.Mention{WireFact: analyze.WireFact{
				Field: "payment_period", Value: json.RawMessage(fmt.Sprintf(`"%04d-%02d"`, y, m))},
				Start: min(year.Start, month.Start), End: max(year.End, month.End)})
		}
	}
	return out
}
