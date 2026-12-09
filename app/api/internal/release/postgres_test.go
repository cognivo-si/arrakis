package release

import (
	"bytes"
	"context"
	"crypto/rand"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgconn"
	"github.com/jackc/pgx/v5/stdlib"
	"github.com/pressly/goose/v3"
)

func TestPostgresRelease(t *testing.T) {
	dsn := os.Getenv("TEST_DATABASE_URL")
	if dsn == "" {
		t.Skip("TEST_DATABASE_URL is unset")
	}
	ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
	defer cancel()
	conn := migratedTestDB(ctx, t, dsn)
	v := newValidator(t)
	demo := validated(t, v, demoDir)
	fixture := validated(t, v, mlFixtureDir)

	t.Run("import_and_reimport", func(t *testing.T) {
		requireImport(ctx, t, conn, demo, true)
		requireImport(ctx, t, conn, fixture, true)
		requireCount(ctx, t, conn, "SELECT count(*) FROM active_bundle", 0)
		requireCount(ctx, t, conn, "SELECT count(*) FROM bundles", 2)
		requireCount(ctx, t, conn, "SELECT count(*) FROM provision_versions", 5)
		requireCount(ctx, t, conn, "SELECT count(*) FROM spans", 5)
		requireCount(ctx, t, conn, "SELECT count(*) FROM rules WHERE status = 'draft'", 4)
		requireCount(ctx, t, conn, "SELECT count(*) FROM claim_renderings WHERE review_status = 'draft'", 12)
		requireCount(ctx, t, conn, "SELECT count(*) FROM referral_channels", 0)
		requireCount(ctx, t, conn, `
			SELECT count(*) FROM rule_evidence_groups WHERE rule_id = 'P1' AND rule_revision = 1 AND group_no = 1`, 2)
		var importedAt time.Time
		if err := conn.QueryRow(ctx, "SELECT imported_at FROM bundles WHERE release_id = $1", demo.manifest.ReleaseID).Scan(&importedAt); err != nil {
			t.Fatal("could not read initial import timestamp")
		}
		requireImport(ctx, t, conn, demo, false)
		requireImport(ctx, t, conn, fixture, false)
		requireCount(ctx, t, conn, "SELECT count(*) FROM bundles WHERE release_id = $1 AND imported_at = $2",
			1, demo.manifest.ReleaseID, importedAt)

		dir := copyRelease(t, demoDir)
		editManifest(t, dir, func(m *manifestDoc) { m.CreatedAt = m.CreatedAt.Add(time.Second) })
		conflict := validated(t, v, dir)
		if _, err := Import(ctx, conn, conflict); !errors.Is(err, errReleaseConflict) {
			t.Fatalf("conflicting manifest: %v", err)
		}
		requireCount(ctx, t, conn, "SELECT count(*) FROM bundles", 2)
	})

	t.Run("immutable_provision", func(t *testing.T) {
		dir := copyRelease(t, demoDir)
		editManifest(t, dir, func(m *manifestDoc) { m.ReleaseID = "changed-provision" })
		editRow(t, dir, provisionFile, 1, func(p *provision) {
			p.SourceText += " "
			p.SourceTextSHA256 = digest([]byte(p.SourceText))
		})
		changed := validated(t, v, dir)
		if _, err := Import(ctx, conn, changed); !errors.Is(err, errProvisionConflict) {
			t.Fatalf("conflicting provision version: %v", err)
		}
		requireCount(ctx, t, conn, "SELECT count(*) FROM bundles WHERE release_id = 'changed-provision'", 0)
		requireCount(ctx, t, conn, "SELECT count(*) FROM provision_versions WHERE provision_version_id = $1 AND source_text_sha256 = $2",
			1, draft253, demo.provisions[1].SourceTextSHA256)

		_, err := conn.Exec(ctx, "UPDATE provision_versions SET source_text = source_text || ' ' WHERE provision_version_id = $1", draft253)
		requireSQLState(t, err, "23514")
	})

	t.Run("activation_and_cross_bundle_withdrawals", func(t *testing.T) {
		dir := copyRelease(t, demoDir)
		path := filepath.Join(dir, manifestFile)
		original := mustRead(t, path)
		updated := bytes.Replace(original, []byte(`"demo-draft-r1"`), []byte(`"demo-draft-r2-test"`), 1)
		if bytes.Equal(updated, original) {
			t.Fatal("could not change only the release ID")
		}
		mustWrite(t, path, updated)
		next := validated(t, v, dir)
		requireImport(ctx, t, conn, next, true)
		requireCount(ctx, t, conn, "SELECT count(*) FROM bundle_provisions WHERE provision_version_id = $1", 2, draft253)
		requireCount(ctx, t, conn, `SELECT count(*) FROM bundle_rules
			WHERE rule_id = 'W1' AND rule_revision = 1 AND bundle_id IN ($1, $2)`, 2, demo.digest, next.digest)
		requireCount(ctx, t, conn, `SELECT count(*) FROM rules
			WHERE rule_id = 'W1' AND revision = 1 AND introduced_in_bundle_id = $1`, 1, demo.digest)
		if err := Activate(ctx, conn, demo.manifest.ReleaseID); err != nil {
			t.Fatal(err)
		}
		if err := Activate(ctx, conn, next.manifest.ReleaseID); err != nil {
			t.Fatal(err)
		}
		if err := Activate(ctx, conn, "absent-release"); err == nil {
			t.Fatal("activation accepted an unknown release")
		}
		requireCount(ctx, t, conn, "SELECT count(*) FROM active_bundle", 1)
		requireCount(ctx, t, conn, "SELECT count(*) FROM active_bundle WHERE id = 1 AND bundle_id = $1", 1, next.digest)

		_, err := conn.Exec(ctx, `
			INSERT INTO withdrawals (withdrawal_id, target_kind, target_id, reason_code, withdrawn_at)
			VALUES ('00000000-0000-4000-8000-000000000001', 'provision_version', $1, 'test_withdrawal', now())`, draft253)
		if err != nil {
			t.Fatal("could not record withdrawal")
		}
		requireCount(ctx, t, conn, `
			SELECT count(DISTINCT membership.bundle_id)
			FROM bundle_rules membership
			JOIN rule_evidence_groups e USING (rule_id, rule_revision)
			JOIN spans s ON s.span_id = e.span_id
			JOIN withdrawals w ON w.target_kind = 'provision_version' AND w.target_id = s.provision_version_id
			WHERE membership.rule_id = 'W1'`, 2)
	})

	t.Run("retrieval_timestamp_is_bundle_local", func(t *testing.T) {
		dir := copyRelease(t, demoDir)
		editManifest(t, dir, func(m *manifestDoc) { m.ReleaseID = "retrieval-timestamp-test" })
		original := demo.provisions[1].RetrievedAt
		updated := original.Add(time.Hour)
		editRow(t, dir, provisionFile, 1, func(p *provision) { p.RetrievedAt = updated })
		release := validated(t, v, dir)
		requireImport(ctx, t, conn, release, true)
		requireCount(ctx, t, conn, `SELECT count(*) FROM bundle_provisions
			WHERE provision_version_id = $1 AND ((bundle_id = $2 AND retrieved_at = $3)
			OR (bundle_id = $4 AND retrieved_at = $5))`, 2, draft253, demo.digest, original, release.digest, updated)
		requireCount(ctx, t, conn, `SELECT count(*) FROM provision_versions
			WHERE provision_version_id = $1 AND source_text_sha256 = $2`, 1, draft253, demo.provisions[1].SourceTextSHA256)
	})

	t.Run("rule_revision_conflicts", func(t *testing.T) {
		for _, variant := range []struct {
			name string
			edit func(*rule)
		}{
			{"field", func(r *rule) { r.NextActionID = "different_action" }},
			{"evidence", func(r *rule) { r.Evidence[0][0].End-- }},
		} {
			t.Run(variant.name, func(t *testing.T) {
				dir := copyRelease(t, demoDir)
				editManifest(t, dir, func(m *manifestDoc) { m.ReleaseID = "rule-conflict-" + variant.name })
				editRow(t, dir, ruleFile, 0, variant.edit)
				candidate := validated(t, v, dir)
				if _, err := Import(ctx, conn, candidate); !errors.Is(err, errRuleConflict) {
					t.Fatalf("conflicting rule revision: %v", err)
				}
				requireCount(ctx, t, conn, "SELECT count(*) FROM bundles WHERE bundle_id = $1", 0, candidate.digest)
			})
		}
	})

	t.Run("claim_revision_is_pinned_per_bundle", func(t *testing.T) {
		dir := copyRelease(t, demoDir)
		editManifest(t, dir, func(m *manifestDoc) { m.ReleaseID = "draft-wording-update" })
		editRow(t, dir, ruleFile, 0, func(r *rule) {
			for i := range r.Renderings {
				r.Renderings[i].Revision = 2
			}
			r.Renderings[0].Text = "DRAFT – yangi namoyish matni."
		})
		updated := validated(t, v, dir)
		requireImport(ctx, t, conn, updated, true)
		requireCount(ctx, t, conn, `SELECT count(*) FROM bundle_rules
			WHERE bundle_id = $1 AND rule_id = 'W1' AND rule_revision = 1`, 1, updated.digest)
		requireCount(ctx, t, conn, `SELECT count(*) FROM bundle_claim_renderings
			WHERE claim_id = 'W1-notice' AND ((bundle_id = $1 AND claim_revision = 1)
			OR (bundle_id = $2 AND claim_revision = 2))`, 6, demo.digest, updated.digest)
		requireCount(ctx, t, conn, `SELECT count(DISTINCT text) FROM claim_renderings
			WHERE claim_id = 'W1-notice' AND locale = 'uz_latn' AND revision IN (1, 2)`, 2)

		editManifest(t, dir, func(m *manifestDoc) { m.ReleaseID = "claim-conflict" })
		editRow(t, dir, ruleFile, 0, func(r *rule) { r.Renderings[0].Text += " " })
		conflict := validated(t, v, dir)
		if _, err := Import(ctx, conn, conflict); !errors.Is(err, errClaimConflict) {
			t.Fatalf("conflicting claim revision: %v", err)
		}
		requireCount(ctx, t, conn, "SELECT count(*) FROM bundles WHERE bundle_id = $1", 0, conflict.digest)
	})

	t.Run("review_metadata_is_bundle_local", func(t *testing.T) {
		dir := copyRelease(t, demoDir)
		editManifest(t, dir, func(m *manifestDoc) {
			m.ReleaseID, m.Environment = "reviewed-metadata-test", "reviewed"
		})
		editRow(t, dir, provisionFile, 1, func(p *provision) {
			from, until := "2025-01-01", "2030-01-01"
			p.Reviewed, p.ValidityReviewed = true, true
			p.ValidFrom, p.ValidUntilExclusive = &from, &until
			p.ValidityProvenance = "reviewer_manual"
		})
		editRow(t, dir, ruleFile, 0, func(r *rule) {
			r.Revision = 2
			approveRule(r)
			for i := range r.Renderings {
				r.Renderings[i].Revision = 3
			}
		})
		reviewed := validated(t, v, dir)
		requireImport(ctx, t, conn, reviewed, true)
		requireCount(ctx, t, conn, `SELECT count(*) FROM bundle_provisions
			WHERE bundle_id = $1 AND provision_version_id = $2 AND NOT reviewed AND NOT validity_reviewed`,
			1, demo.digest, draft253)
		requireCount(ctx, t, conn, `SELECT count(*) FROM bundle_provisions
			WHERE bundle_id = $1 AND provision_version_id = $2 AND reviewed AND validity_reviewed
			AND validity_provenance = 'reviewer_manual' AND valid_from = DATE '2025-01-01'
			AND valid_until_exclusive = DATE '2030-01-01'`, 1, reviewed.digest, draft253)
		requireCount(ctx, t, conn, "SELECT count(*) FROM provision_versions WHERE provision_version_id = $1", 1, draft253)
		requireCount(ctx, t, conn, `SELECT count(*) FROM bundle_rules b JOIN rules r
			ON (r.rule_id, r.revision) = (b.rule_id, b.rule_revision)
			WHERE b.bundle_id = $1 AND r.rule_id = 'W1' AND r.status = 'approved'`, 1, reviewed.digest)

		_, err := conn.Exec(ctx, `INSERT INTO bundle_rules (bundle_id, rule_id, rule_revision)
			VALUES ($1, 'W1', 2)`, demo.digest)
		requireSQLState(t, err, "23505")
		if pgErr, ok := errors.AsType[*pgconn.PgError](err); !ok || pgErr.ConstraintName != "bundle_rules_one_revision" {
			t.Fatal("inserting a second rule revision must hit the one-revision constraint")
		}
	})

	t.Run("decision_events_schema", func(t *testing.T) {
		requireDecisionEventColumns(ctx, t, conn)
		_, err := conn.Exec(ctx, `
			INSERT INTO decision_events (request_id, state, reason_code, latency_ms, fallback)
			VALUES ('00000000-0000-4000-8000-000000000002', 'unavailable', 'free text!', 0, 'none')`)
		requireSQLState(t, err, "23514")
		_, err = conn.Exec(ctx, `
			INSERT INTO decision_events (request_id, state, reason_code, latency_ms, fallback)
			VALUES ('00000000-0000-4000-8000-000000000002', 'unavailable', 'db_unavailable', 0, 'none')`)
		if err != nil {
			t.Fatal("valid bounded event codes were rejected")
		}
		_, err = conn.Exec(ctx, `
			INSERT INTO decision_events (request_id, state, reason_code, latency_ms, fallback, answer_level)
			VALUES ('00000000-0000-4000-8000-000000000003', 'guide', 'guide', 0, 'none', 'free text')`)
		requireSQLState(t, err, "23514")
	})
}

func migratedTestDB(ctx context.Context, t *testing.T, dsn string) *pgx.Conn {
	t.Helper()
	admin, err := pgx.Connect(ctx, dsn)
	if err != nil {
		t.Fatal("TEST_DATABASE_URL connection failed")
	}
	t.Cleanup(func() { _ = admin.Close(context.Background()) })
	schema := "huquqim_test_" + strings.ToLower(rand.Text())
	identifier := pgx.Identifier{schema}.Sanitize()
	if _, err := admin.Exec(ctx, "CREATE SCHEMA "+identifier); err != nil {
		t.Fatal("could not create isolated integration test schema")
	}
	t.Cleanup(func() {
		cleanup, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		if _, err := admin.Exec(cleanup, "DROP SCHEMA "+identifier+" CASCADE"); err != nil {
			t.Error("could not remove isolated integration test schema")
		}
	})
	config, err := pgx.ParseConfig(dsn)
	if err != nil {
		t.Fatal("TEST_DATABASE_URL configuration is invalid")
	}
	config.RuntimeParams["search_path"] = schema
	conn, err := pgx.ConnectConfig(ctx, config)
	if err != nil {
		t.Fatal("could not connect to isolated integration test schema")
	}
	t.Cleanup(func() { _ = conn.Close(context.Background()) })

	db := stdlib.OpenDB(*config)
	t.Cleanup(func() { _ = db.Close() })
	provider, err := goose.NewProvider(goose.DialectPostgres, db, os.DirFS("../../../db/migrations"))
	if err != nil {
		t.Fatal(err)
	}
	if results, err := provider.UpTo(ctx, 1); err != nil || len(results) != 1 {
		t.Fatalf("migration to version 1: %v, total %d", err, len(results))
	}
	seedVersionOne(t, ctx, conn)
	if results, err := provider.UpTo(ctx, 2); err != nil || len(results) != 1 {
		t.Fatalf("migration to version 2: %v, total %d", err, len(results))
	}
	requireCount(ctx, t, conn, "SELECT count(*) FROM bundle_rules WHERE rule_id = 'old-rule' AND rule_revision = 1", 1)
	requireCount(ctx, t, conn, `SELECT count(*) FROM rules
		WHERE rule_id = 'old-rule' AND introduced_in_bundle_id = repeat('a', 64)`, 1)
	requireCount(ctx, t, conn, `SELECT count(*) FROM bundle_provisions
		WHERE provision_version_id = 'old-provision' AND reviewed AND validity_reviewed
		AND retrieved_at = TIMESTAMPTZ '2025-02-03T04:05:06Z'
		AND validity_provenance = 'reviewer_manual' AND valid_from = DATE '2025-01-01'
		AND valid_until_exclusive = DATE '2030-01-01'`, 1)
	requireCount(ctx, t, conn, `SELECT count(*) FROM bundle_claim_renderings
		WHERE claim_id = 'old-claim' AND claim_revision = 1 AND locale = 'uz_latn'`, 1)
	migrateGeneralAnswers(t, ctx, conn, provider)
	if results, err := provider.DownTo(ctx, 1); err != nil || len(results) != 1 {
		t.Fatalf("downgrade to version 1: %v, total %d", err, len(results))
	}
	requireCount(ctx, t, conn, `SELECT count(*) FROM provision_versions
		WHERE provision_version_id = 'old-provision' AND reviewed AND validity_reviewed
		AND retrieved_at = TIMESTAMPTZ '2025-02-03T04:05:06Z'`, 1)
	requireCount(ctx, t, conn, `SELECT count(*) FROM rules
		WHERE rule_id = 'old-rule' AND bundle_id = repeat('a', 64)`, 1)
	if results, err := provider.DownTo(ctx, 0); err != nil || len(results) != 1 {
		t.Fatalf("downgrade to version 0: %v, total %d", err, len(results))
	}
	requireCount(ctx, t, conn, `
		SELECT count(*) FROM information_schema.tables WHERE table_schema = current_schema()
		AND table_name IN ('bundles', 'active_bundle', 'provision_versions', 'bundle_provisions', 'bundle_rules',
			'spans', 'rules', 'rule_evidence_groups', 'claim_renderings', 'bundle_claim_renderings',
			'referral_channels', 'withdrawals', 'decision_events', 'users')`, 0)
	if results, err := provider.Up(ctx); err != nil || len(results) != 5 {
		t.Fatalf("second migration up: %v, total %d", err, len(results))
	}
	return conn
}

// migrateGeneralAnswers checks that existing events default to guided and that recorded general
// answers block the downgrade instead of being silently dropped.
func migrateGeneralAnswers(t *testing.T, ctx context.Context, conn *pgx.Conn, provider *goose.Provider) {
	t.Helper()
	insert := `INSERT INTO decision_events (request_id, state, reason_code, latency_ms, fallback)
		VALUES ($1, 'guide', 'none', 1, 'none')`
	if _, err := conn.Exec(ctx, insert, "00000000-0000-4000-8000-0000000000a1"); err != nil {
		t.Fatal("could not seed a version 2 decision event")
	}
	if results, err := provider.UpTo(ctx, 3); err != nil || len(results) != 1 {
		t.Fatalf("migration to version 3: %v, total %d", err, len(results))
	}
	requireCount(ctx, t, conn, "SELECT count(*) FROM decision_events WHERE answer_level = 'guided'", 1)
	general := "00000000-0000-4000-8000-0000000000a2"
	if _, err := conn.Exec(ctx, `INSERT INTO decision_events (request_id, state, reason_code, latency_ms, fallback, answer_level)
		VALUES ($1, 'guide', 'none', 1, 'none', 'general')`, general); err != nil {
		t.Fatal("could not record a general decision event")
	}
	if _, err := provider.DownTo(ctx, 2); err == nil {
		t.Fatal("downgrade must refuse to drop recorded general answers")
	}
	requireCount(ctx, t, conn, "SELECT count(*) FROM decision_events WHERE answer_level = 'general'", 1)
	if _, err := conn.Exec(ctx, "DELETE FROM decision_events"); err != nil {
		t.Fatal("could not clear decision events")
	}
	if results, err := provider.DownTo(ctx, 2); err != nil || len(results) != 1 {
		t.Fatalf("downgrade to version 2: %v, total %d", err, len(results))
	}
}

func seedVersionOne(t *testing.T, ctx context.Context, conn *pgx.Conn) {
	t.Helper()
	_, err := conn.Exec(ctx, `
		INSERT INTO bundles (bundle_id, release_id, environment, manifest_sha256, created_at)
		VALUES (repeat('a', 64), 'legacy', 'reviewed', repeat('b', 64), now());
		INSERT INTO provision_versions (provision_version_id, bundle_id, official_act_id, act_title,
			article_locator, source_language, source_url, source_text, source_text_sha256,
			retrieved_at, valid_from, valid_until_exclusive, validity_reviewed, validity_provenance, reviewed)
		VALUES ('old-provision', repeat('a', 64), 'act', 'Test act', '1', 'uz_latn',
			'https://example.invalid', 'Test source', repeat('c', 64),
			TIMESTAMPTZ '2025-02-03T04:05:06Z', DATE '2025-01-01', DATE '2030-01-01', true, 'reviewer_manual', true);
		INSERT INTO bundle_provisions (bundle_id, provision_version_id, is_related)
		VALUES (repeat('a', 64), 'old-provision', false);
		INSERT INTO rules (rule_id, revision, bundle_id, journey, status, fact_predicates,
			required_facts, permitted_claim_ids, next_action_id, locales, risk)
		VALUES ('old-rule', 1, repeat('a', 64), 'wages', 'draft', '[]', '{}',
			ARRAY['old-claim'], 'pending_review', ARRAY['uz_latn'], 'normal');
		INSERT INTO claim_renderings (claim_id, locale, text, review_status)
		VALUES ('old-claim', 'uz_latn', 'DRAFT', 'draft');`)
	if err != nil {
		t.Fatal("could not seed version 1 migration rows")
	}
}

func requireImport(ctx context.Context, t *testing.T, conn *pgx.Conn, r *Release, want bool) {
	t.Helper()
	if added, err := Import(ctx, conn, r); err != nil || added != want {
		t.Fatalf("import = %v, %v; want %v with no error", added, err, want)
	}
}

func requireCount(ctx context.Context, t *testing.T, conn *pgx.Conn, query string, want int, args ...any) {
	t.Helper()
	var count int
	if err := conn.QueryRow(ctx, query, args...).Scan(&count); err != nil {
		t.Fatal("database count query failed")
	}
	if count != want {
		t.Fatalf("database count = %d, want %d", count, want)
	}
}

func requireSQLState(t *testing.T, err error, code string) {
	t.Helper()
	if pgErr, ok := errors.AsType[*pgconn.PgError](err); !ok || pgErr.Code != code {
		t.Fatalf("expected PostgreSQL SQLSTATE %s", code)
	}
}

func requireDecisionEventColumns(ctx context.Context, t *testing.T, conn *pgx.Conn) {
	t.Helper()
	rows, err := conn.Query(ctx, `
		SELECT column_name || ':' || data_type FROM information_schema.columns
		WHERE table_schema = current_schema() AND table_name = 'decision_events'`)
	if err != nil {
		t.Fatal("could not read decision event columns")
	}
	actual, err := pgx.CollectRows(rows, pgx.RowTo[string])
	if err != nil {
		t.Fatal("could not collect decision event columns")
	}
	want := []string{
		"request_id:uuid", "bundle_id:text", "journey:text", "state:text",
		"rule_id:text", "rule_revision:integer", "reason_code:text",
		"latency_ms:integer", "fallback:text", "created_at:timestamp with time zone", "answer_level:text",
	}
	slices.Sort(actual)
	slices.Sort(want)
	if !slices.Equal(actual, want) {
		t.Fatalf("decision event columns differ from the bounded allowlist: %v", actual)
	}
}
