package httpapi

import (
	"context"
	"crypto/rand"
	"encoding/json"
	"net/http"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"
	"github.com/jackc/pgx/v5/stdlib"
	"github.com/pressly/goose/v3"

	"github.com/sunnakh/huquqim-app/api/internal/analyze"
	"github.com/sunnakh/huquqim-app/api/internal/analyzestub"
	"github.com/sunnakh/huquqim-app/api/internal/engine"
	"github.com/sunnakh/huquqim-app/api/internal/guidetest"
	"github.com/sunnakh/huquqim-app/api/internal/release"
	"github.com/sunnakh/huquqim-app/api/internal/store"
)

func TestPostgresGuide(t *testing.T) {
	dsn := os.Getenv("TEST_DATABASE_URL")
	if dsn == "" {
		t.Skip("TEST_DATABASE_URL is unset")
	}
	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Minute)
	defer cancel()
	pool := importDemo(t, ctx, dsn)
	chain := analyze.Chain{Remote: guidetest.Remote(t, guidetest.InMemory(guidetest.Stub(t, analyzestub.Options{})))}
	client := newTestClient(t, store.New(pool), chain, Options{AllowDraft: true, IPPerMinute: 2000})
	if client.raw(t, http.MethodGet, "/readyz", "", "", "").Code != http.StatusNoContent {
		t.Fatal("the active demo should make the API ready")
	}
	const runs = 200
	t.Run("wages_http_latency_200", func(t *testing.T) {
		times := make([]time.Duration, 0, runs)
		for range runs {
			start := time.Now()
			client.token, client.cookie = nil, nil
			prepareWages(t, client)
			d := client.step(t, nil, proposeWageYear(t, client))
			requireWageGuide(t, d)
			times = append(times, time.Since(start))
		}
		slices.Sort(times)
		p50, p95 := times[(runs*50+99)/100-1], times[(runs*95+99)/100-1]
		t.Logf("Postgres wages flow with Analyze v1 stub, n=%d p50=%s p95=%s", runs, p50, p95)
		if p95 > 2*time.Second {
			t.Fatalf("flow p95 = %s, exceeds 2s", p95)
		}
	})

	t.Run("span_withdrawal_withholds_guide", func(t *testing.T) {
		client.token, client.cookie = nil, nil
		prepareWages(t, client)
		requireWageGuide(t, client.step(t, nil, proposeWageYear(t, client)))
		_, err := pool.Exec(ctx, `INSERT INTO withdrawals (withdrawal_id,target_kind,target_id,reason_code,withdrawn_at)
			VALUES ($1,'span',$2,'integration_test',now())`, engine.ID("withdrawal", "test"), guidetest.WageSpan)
		if err != nil {
			t.Fatal("could not insert the test withdrawal")
		}
		d := client.step(t, nil)
		if d.State != engine.Limited || engine.Text(d.Reason) != "withdrawn" || len(d.Claims) != 0 {
			t.Fatalf("withdrawn guide returned %s/%s", d.State, engine.Text(d.Reason))
		}
	})

	t.Run("decision_events_are_metadata_only", func(t *testing.T) {
		rows, err := pool.Query(ctx, "SELECT to_jsonb(e) FROM decision_events e")
		if err != nil {
			t.Fatal("could not read persisted decision events")
		}
		values, err := pgx.CollectRows(rows, pgx.RowTo[json.RawMessage])
		if err != nil {
			t.Fatal("could not decode persisted decision events")
		}
		if len(values) != (runs+1)*4+1 {
			t.Fatalf("decision events = %d, want %d", len(values), (runs+1)*4+1)
		}
		want := []string{"answer_level", "bundle_id", "created_at", "fallback", "journey", "latency_ms", "reason_code",
			"request_id", "rule_id", "rule_revision", "state"}
		for _, raw := range values {
			var event map[string]json.RawMessage
			if err := json.Unmarshal(raw, &event); err != nil {
				t.Fatal("invalid event data")
			}
			keys := make([]string, 0, len(event))
			for key := range event {
				keys = append(keys, key)
			}
			slices.Sort(keys)
			if !slices.Equal(keys, want) {
				t.Fatalf("unexpected event columns: %v", keys)
			}
			for _, privateValue := range []string{guidetest.Demos[0].Wages, `"2026"`, `"partial"`, *client.token} {
				if strings.Contains(string(raw), privateValue) {
					t.Fatal("event contained private turn data")
				}
			}
		}
		if client.log.Len() != 0 {
			t.Fatal("unexpected diagnostics during the integration flow")
		}
	})

	t.Run("general_answer_reads_ranked_passages", func(t *testing.T) {
		repo := store.New(pool)
		snap, err := repo.LoadSnapshot(ctx, "wages")
		if err != nil {
			t.Fatal("could not load the active snapshot")
		}
		art13, art253 := "lexuz:-4704:uz_latn:0:13", "lexuz:-6257288:uz_latn:0:253"
		passages, err := repo.LoadPassages(ctx, snap.BundleID, []string{art253, "missing:1", art13})
		if err != nil || len(passages) != 2 || passages[0].ID != art253 || passages[1].ID != art13 ||
			passages[0].Text == "" || passages[0].URL == "" || passages[0].Locator == "" {
			t.Fatal("passages must load in ranking order and skip unknown IDs")
		}
		quote := string([]rune(passages[0].Text)[:40])
		gen := &fakeGenerator{replies: []engine.Generated{{Claims: []engine.GeneratedClaim{{Text: "Ma'lumot.",
			Citations: []engine.GeneratedCitation{{ProvisionID: art253, Quote: quote}}}}}}}
		resolver := resolverFunc(func(context.Context, analyze.In) (engine.Proposals, string) {
			return engine.Proposals{Other: true, Domain: "employment", Candidates: []string{art253}}, "none"
		})
		general := newTestClient(t, repo, resolver, Options{AllowDraft: true, IPPerMinute: 2000, Generator: gen})
		question := "Ish beruvchi bilan kelishmovchilik bo'ldi, nima qilay?"
		d := general.step(t, &question)
		if d.State != engine.Guide || d.AnswerLevel != engine.LevelGeneral || len(d.Claims) != 1 {
			t.Fatalf("general answer = %s/%s", d.State, d.AnswerLevel)
		}
		var level string
		var journey *string
		if err := pool.QueryRow(ctx, `SELECT answer_level, journey FROM decision_events WHERE request_id=$1`,
			d.RequestID).Scan(&level, &journey); err != nil || level != engine.LevelGeneral || journey != nil {
			t.Fatal("the general event must be stored with its level and no journey")
		}
		if _, err := pool.Exec(ctx, `INSERT INTO withdrawals (withdrawal_id,target_kind,target_id,reason_code,withdrawn_at)
			VALUES ($1,'provision_version',$2,'integration_test',now())`, engine.ID("withdrawal", "general"), art253); err != nil {
			t.Fatal("could not withdraw the provision")
		}
		passages, err = repo.LoadPassages(ctx, snap.BundleID, []string{art253, art13})
		if err != nil || len(passages) != 1 || passages[0].ID != art13 {
			t.Fatal("a withdrawn provision must not reach Generate")
		}
	})

	t.Run("google_users_upsert_by_subject", func(t *testing.T) {
		repo := store.New(pool)
		first, err := repo.UpsertGoogleUser(ctx, "google-sub-1", "old@example.invalid", "Old Name")
		if err != nil {
			t.Fatal("could not insert a user")
		}
		again, err := repo.UpsertGoogleUser(ctx, "google-sub-1", "new@example.invalid", "New Name")
		if err != nil || again != first {
			t.Fatal("the same Google account must keep its user ID")
		}
		user, ok, err := repo.LoadUser(ctx, first)
		if err != nil || !ok || user.Email != "new@example.invalid" || user.Name != "New Name" {
			t.Fatal("a returning sign-in must refresh the email and name")
		}
		if _, ok, err := repo.LoadUser(ctx, "00000000-0000-4000-8000-000000000000"); ok || err != nil {
			t.Fatal("an unknown user ID is signed out, not an error")
		}
		if _, ok, err := repo.LoadUser(ctx, "not-a-uuid"); ok || err != nil {
			t.Fatal("a malformed user ID is signed out, not an error")
		}
	})

	t.Run("dismissal_span_withdrawal_preserves_professional_help", func(t *testing.T) {
		client.token, client.cookie = nil, nil
		cue := "Meni ishdan bo‘shatishdi."
		pending := client.step(t, &cue)
		requireDismissalQuestion(t, pending)
		before := client.step(t, nil, answer(pending, `"yes"`))
		requireProfessionalHelp(t, before)
		if !before.Draft || len(before.Claims) != 1 || len(before.Claims[0].Citations) != 1 ||
			before.Claims[0].Citations[0].SpanID != dismissalSpan || before.NextAction == nil {
			t.Fatal("expected draft dismissal guidance with the Art. 153 span before withdrawal")
		}
		_, err := pool.Exec(ctx, `INSERT INTO withdrawals (withdrawal_id,target_kind,target_id,reason_code,withdrawn_at)
			VALUES ($1,'span',$2,'integration_test',now())`, engine.ID("withdrawal", "risk-span"), dismissalSpan)
		if err != nil {
			t.Fatal("could not withdraw the Art. 153 span")
		}
		client.token = &pending.StateToken
		after := client.step(t, nil, answer(pending, `"yes"`))
		requireProfessionalHelp(t, after)
		if after.Draft || len(after.Claims) != 0 || after.NextAction != nil || !slices.Equal(after.Channels, before.Channels) {
			t.Fatal("professional_help should preserve escalation and channels with draft guidance withheld")
		}
	})

	t.Run("risk_rule_withdrawal_resumes_normal_evaluation", func(t *testing.T) {
		client.token, client.cookie = nil, nil
		purchase := preparePurchase(t, client, guidetest.Demos[0].Purchase)
		cue := "Meni ishdan bo‘shatishdi."
		risk := client.step(t, &cue, answer(purchase, `"business"`))
		requireDismissalQuestion(t, risk)
		requireProfessionalHelp(t, client.step(t, nil, answer(risk, `"yes"`)))
		_, err := pool.Exec(ctx, `INSERT INTO withdrawals (withdrawal_id,target_kind,target_id,reason_code,withdrawn_at)
			VALUES ($1,'rule','RISK-DISMISSAL:1','integration_test',now())`, engine.ID("withdrawal", "risk-rule"))
		if err != nil {
			t.Fatal("could not withdraw the dismissal rule revision")
		}
		requirePurchaseGuide(t, client.step(t, nil))
	})
}

func importDemo(t *testing.T, ctx context.Context, dsn string) *pgxpool.Pool {
	t.Helper()
	admin, err := pgx.Connect(ctx, dsn)
	if err != nil {
		t.Fatal("TEST_DATABASE_URL connection failed")
	}
	t.Cleanup(func() { _ = admin.Close(context.Background()) })
	name := "guide_test_" + strings.ToLower(rand.Text())
	schema := pgx.Identifier{name}.Sanitize()
	if _, err := admin.Exec(ctx, "CREATE SCHEMA "+schema); err != nil {
		t.Fatal("could not create an isolated guide test schema")
	}
	t.Cleanup(func() {
		cleanup, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		if _, err := admin.Exec(cleanup, "DROP SCHEMA "+schema+" CASCADE"); err != nil {
			t.Error("could not remove the isolated guide test schema")
		}
	})
	settings, err := pgxpool.ParseConfig(dsn)
	if err != nil {
		t.Fatal("invalid test database configuration")
	}
	settings.ConnConfig.RuntimeParams["search_path"] = name
	sqlDB := stdlib.OpenDB(*settings.ConnConfig)
	defer func() { _ = sqlDB.Close() }()
	provider, err := goose.NewProvider(goose.DialectPostgres, sqlDB, os.DirFS("../../../db/migrations"))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := provider.Up(ctx); err != nil {
		t.Fatal(err)
	}

	validator, err := release.NewValidator(guidetest.ContractsDir)
	if err != nil {
		t.Fatal(err)
	}
	demo, err := validator.Validate(guidetest.ReleaseDir)
	if err != nil {
		t.Fatal(err)
	}
	pool, err := pgxpool.NewWithConfig(ctx, settings)
	if err != nil {
		t.Fatal("could not create the guide test pool")
	}
	t.Cleanup(pool.Close)
	importConnection, err := pool.Acquire(ctx)
	if err != nil {
		t.Fatal("could not acquire an importer connection")
	}
	defer importConnection.Release()
	if added, err := release.Import(ctx, importConnection.Conn(), demo); err != nil || !added {
		t.Fatal("could not import the validated demo")
	}
	if err := release.Activate(ctx, importConnection.Conn(), "demo-draft-r1"); err != nil {
		t.Fatal("could not activate the demo release")
	}
	return pool
}
