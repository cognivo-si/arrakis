package generate

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/sunnakh/huquqim-app/api/internal/engine"
)

const schemaPath = "../../../contracts/generate.schema.json"

var input = In{RequestID: "req-1", ReleaseID: "rel-1", Question: "Ijara shartnomasi qachon bekor qilinadi?", Locale: "uz_latn",
	Domain: "housing", Passages: []engine.Passage{{ID: "p1", ActTitle: "Act", Locator: "1-modda", Language: "uz_latn", Text: "Matn bir."}}}

func server(t *testing.T, handler http.HandlerFunc) *Client {
	t.Helper()
	srv := httptest.NewServer(handler)
	t.Cleanup(srv.Close)
	client, err := New(srv.URL, "secret", schemaPath, 200*time.Millisecond, nil)
	if err != nil {
		t.Fatal(err)
	}
	return client
}

func reply(w http.ResponseWriter, body string) {
	w.Header().Set("Content-Type", "application/json")
	_, _ = io.WriteString(w, body)
}

func TestGenerateClient(t *testing.T) {
	t.Run("sends_the_contract_and_decodes_the_reply", func(t *testing.T) {
		var got WireRequest
		client := server(t, func(w http.ResponseWriter, r *http.Request) {
			if r.Header.Get("Authorization") != "Bearer secret" {
				w.WriteHeader(http.StatusUnauthorized)
				return
			}
			_ = json.NewDecoder(r.Body).Decode(&got)
			reply(w, `{"request_id":"req-1","model_revision":"m1","abstain":false,"claims":[{"text":"T","citations":[{"provision_version_id":"p1","quote":"Matn bir va ikki"}]}],"follow_up_question":"Qachon?","risk_flags":["deadline"]}`)
		})
		out, err := client.Generate(context.Background(), input)
		if err != nil || len(out.Claims) != 1 || out.Claims[0].Citations[0].ProvisionID != "p1" ||
			engine.Text(out.FollowUp) != "Qachon?" || len(out.RiskFlags) != 1 {
			t.Fatalf("decoded reply = %+v, %v", out, err)
		}
		if got.Domain != "housing" || len(got.Passages) != 1 || got.Passages[0].Locator != "1-modda" || got.Facts == nil || got.History == nil {
			t.Fatal("the request must carry every contract field")
		}
	})
	for name, handler := range map[string]http.HandlerFunc{
		"wrong_request_id": func(w http.ResponseWriter, _ *http.Request) {
			reply(w, `{"request_id":"other","model_revision":"m1","abstain":true,"claims":[],"follow_up_question":null,"risk_flags":[]}`)
		},
		"schema_violation": func(w http.ResponseWriter, _ *http.Request) {
			reply(w, `{"request_id":"req-1","model_revision":"m1","abstain":true,"claims":[],"follow_up_question":null,"risk_flags":["bad"]}`)
		},
		"server_error": func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusInternalServerError) },
		"redirect": func(w http.ResponseWriter, r *http.Request) {
			http.Redirect(w, r, "http://example.invalid/", http.StatusFound)
		},
		"timeout": func(w http.ResponseWriter, r *http.Request) {
			select {
			case <-r.Context().Done():
			case <-time.After(500 * time.Millisecond):
			}
		},
	} {
		t.Run(name, func(t *testing.T) {
			if _, err := server(t, handler).Generate(context.Background(), input); err == nil {
				t.Fatal("an untrustworthy reply must be an error")
			}
		})
	}
	t.Run("invalid_request_is_not_sent", func(t *testing.T) {
		called := false
		client := server(t, func(http.ResponseWriter, *http.Request) { called = true })
		bad := input
		bad.Passages = nil
		if _, err := client.Generate(context.Background(), bad); err == nil || called {
			t.Fatal("a request without passages violates the contract and must not be sent")
		}
	})
}

func TestFitPassages(t *testing.T) {
	long := strings.Repeat("ў", MaxPassageText+5)
	items := make([]engine.Passage, engine.MaxPassages+3)
	items[0].Text = long
	fitted := FitPassages(items)
	if len(fitted) != engine.MaxPassages || len([]rune(fitted[0].Text)) != MaxPassageText || items[0].Text != long {
		t.Fatal("passages must be cut to the contract limits without changing the input")
	}
	if Request(In{Domain: "unknown-domain"}).Domain != "other" {
		t.Fatal("an unknown Analyze domain maps to other")
	}
}
