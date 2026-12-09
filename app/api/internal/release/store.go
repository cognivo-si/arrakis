package release

import (
	"context"
	"errors"
	"fmt"
	"slices"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgconn"
)

var (
	errReleaseConflict   = errors.New("release ID already exists with a different manifest SHA-256")
	errProvisionConflict = errors.New("provision version already exists with different immutable content or metadata")
	errRuleConflict      = errors.New("rule revision already exists with different fields or evidence groups")
	errClaimConflict     = errors.New("claim rendering revision already exists with different text or review status")
)

// Import persists a validated release atomically. The bool reports a new import.
func Import(ctx context.Context, conn *pgx.Conn, release *Release) (bool, error) {
	if release == nil || release.digest == "" {
		return false, errors.New("validate the release before importing")
	}
	tx, err := conn.Begin(ctx)
	if err != nil {
		return false, dbError("begin import", err)
	}
	defer func() { _ = tx.Rollback(ctx) }()

	added, err := importRelease(ctx, tx, release)
	if err != nil {
		return false, err
	}
	if err := tx.Commit(ctx); err != nil {
		return false, dbError("commit import", err)
	}
	return added, nil
}

func importRelease(ctx context.Context, tx pgx.Tx, r *Release) (bool, error) {
	bundle := r.digest
	tag, err := tx.Exec(ctx, `
		INSERT INTO bundles (bundle_id, release_id, environment, manifest_sha256, created_at)
		VALUES ($1, $2, $3, $1, $4)
		ON CONFLICT (release_id) DO NOTHING`,
		bundle, r.manifest.ReleaseID, r.manifest.Environment, r.manifest.CreatedAt)
	if err != nil {
		return false, dbError("insert bundle", err)
	}
	if tag.RowsAffected() == 0 {
		var existing string
		err := tx.QueryRow(ctx, "SELECT manifest_sha256 FROM bundles WHERE release_id = $1",
			r.manifest.ReleaseID).Scan(&existing)
		if err != nil {
			return false, dbError("read existing bundle", err)
		}
		if existing != bundle {
			return false, errReleaseConflict
		}
		return false, nil
	}
	for _, p := range r.provisions {
		if err := insertProvision(ctx, tx, bundle, p); err != nil {
			return false, err
		}
	}
	for _, s := range r.spans {
		_, err := tx.Exec(ctx, `
			INSERT INTO spans (span_id, provision_version_id, start_cp, end_cp, quote, quote_sha256)
			VALUES ($1, $2, $3, $4, $5, $6)
			ON CONFLICT (span_id) DO NOTHING`,
			s.ID, s.ProvisionID, s.Start, s.End, s.Quote, s.QuoteSHA256)
		if err != nil {
			return false, dbError("insert span", err)
		}
	}
	for _, rule := range r.rules {
		if err := insertRule(ctx, tx, bundle, rule); err != nil {
			return false, err
		}
	}
	for _, c := range r.channels {
		_, err := tx.Exec(ctx, `
			INSERT INTO referral_channels (bundle_id, channel_id, kind, destination, labels)
			VALUES ($1, $2, $3, $4, $5)`, bundle, c.ID, c.Kind, c.Destination, c.Labels)
		if err != nil {
			return false, dbError("insert referral channel", err)
		}
	}
	return true, nil
}

func insertProvision(ctx context.Context, tx pgx.Tx, bundle string, p provision) error {
	fields := []any{p.ID, p.OfficialActID, p.ActTitle, p.ArticleLocator, p.SourceLanguage,
		p.SourceURL, p.SourceText, p.SourceTextSHA256}
	tag, err := tx.Exec(ctx, `
		INSERT INTO provision_versions (
			provision_version_id, official_act_id, act_title, article_locator, source_language,
			source_url, source_text, source_text_sha256
		) VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
		ON CONFLICT (provision_version_id) DO NOTHING`, fields...)
	if err != nil {
		return dbError("insert provision version", err)
	}
	if tag.RowsAffected() == 0 {
		var matches bool
		err := tx.QueryRow(ctx, `
			SELECT (official_act_id, act_title, article_locator, source_language, source_url,
				source_text, source_text_sha256)
			IS NOT DISTINCT FROM ($2::text, $3::text, $4::text, $5::text, $6::text, $7::text, $8::text)
			FROM provision_versions WHERE provision_version_id = $1`, fields...).Scan(&matches)
		if err != nil {
			return dbError("read existing provision version", err)
		}
		if !matches {
			return errProvisionConflict
		}
	}
	_, err = tx.Exec(ctx, `
		INSERT INTO bundle_provisions (bundle_id, provision_version_id, is_related,
			valid_from, valid_until_exclusive, validity_reviewed, validity_provenance, reviewed, retrieved_at)
		VALUES ($1, $2, $3, $4::text::date, $5::text::date, $6, $7, $8, $9)`,
		bundle, p.ID, p.related, p.ValidFrom, p.ValidUntilExclusive, p.ValidityReviewed, p.ValidityProvenance, p.Reviewed, p.RetrievedAt)
	return dbError("record bundle provision membership", err)
}

func insertRule(ctx context.Context, tx pgx.Tx, bundle string, r rule) error {
	fields := []any{r.ID, r.Revision, r.Journey, r.Status, r.Predicates, r.RequiredFacts,
		r.DateBasis, r.PermittedClaimIDs, r.NextActionID, r.Locales, r.Risk}
	tag, err := tx.Exec(ctx, `
		INSERT INTO rules (rule_id, revision, introduced_in_bundle_id, journey, status, fact_predicates,
			required_facts, date_basis, permitted_claim_ids, next_action_id, locales, risk)
		VALUES ($1, $2, $12, $3, $4, $5, $6, $7, $8, $9, $10, $11)
		ON CONFLICT (rule_id, revision) DO NOTHING`, append(fields, bundle)...)
	if err != nil {
		return dbError("insert rule", err)
	}
	if tag.RowsAffected() == 0 {
		if err := compareRule(ctx, tx, fields, r); err != nil {
			return err
		}
	} else if err := insertRuleEvidence(ctx, tx, r); err != nil {
		return err
	}
	if _, err := tx.Exec(ctx, `
		INSERT INTO bundle_rules (bundle_id, rule_id, rule_revision) VALUES ($1, $2, $3)`,
		bundle, r.ID, r.Revision); err != nil {
		return dbError("record bundle rule membership", err)
	}
	for _, c := range r.Renderings {
		if err := insertRendering(ctx, tx, bundle, c); err != nil {
			return err
		}
	}
	return nil
}

func insertRuleEvidence(ctx context.Context, tx pgx.Tx, r rule) error {
	for group, spans := range r.groups {
		for _, spanID := range spans {
			_, err := tx.Exec(ctx, `
				INSERT INTO rule_evidence_groups (rule_id, rule_revision, group_no, span_id)
				VALUES ($1, $2, $3, $4)`, r.ID, r.Revision, group+1, spanID)
			if err != nil {
				return dbError("insert rule evidence group member", err)
			}
		}
	}
	return nil
}

func compareRule(ctx context.Context, tx pgx.Tx, fields []any, r rule) error {
	var matches bool
	err := tx.QueryRow(ctx, `
		SELECT (journey, status, fact_predicates, required_facts, date_basis,
			permitted_claim_ids, next_action_id, locales, risk)
		IS NOT DISTINCT FROM ($3::text, $4::text, $5::jsonb, $6::text[], $7::text,
			$8::text[], $9::text, $10::text[], $11::text)
		FROM rules WHERE rule_id = $1 AND revision = $2`, fields...).Scan(&matches)
	if err != nil {
		return dbError("read existing rule revision", err)
	}
	if !matches {
		return errRuleConflict
	}
	rows, err := tx.Query(ctx, `
		SELECT group_no, span_id FROM rule_evidence_groups WHERE rule_id = $1 AND rule_revision = $2`,
		r.ID, r.Revision)
	if err != nil {
		return dbError("read rule evidence groups", err)
	}
	type member struct {
		Group int
		Span  string
	}
	stored, err := pgx.CollectRows(rows, pgx.RowToStructByPos[member])
	if err != nil {
		return dbError("read rule evidence groups", err)
	}
	want := 0
	for _, group := range r.groups {
		want += len(group)
	}
	if len(stored) != want {
		return errRuleConflict
	}
	for _, m := range stored {
		if m.Group < 1 || m.Group > len(r.groups) || !slices.Contains(r.groups[m.Group-1], m.Span) {
			return errRuleConflict
		}
	}
	return nil
}

func insertRendering(ctx context.Context, tx pgx.Tx, bundle string, c rendering) error {
	tag, err := tx.Exec(ctx, `
		INSERT INTO claim_renderings (claim_id, revision, locale, text, review_status)
		VALUES ($1, $2, $3, $4, $5)
		ON CONFLICT (claim_id, revision, locale) DO NOTHING`, c.ClaimID, c.Revision, c.Locale, c.Text, c.ReviewStatus)
	if err != nil {
		return dbError("insert claim rendering", err)
	}
	if tag.RowsAffected() == 0 {
		var matches bool
		err = tx.QueryRow(ctx, `
			SELECT text = $4 AND review_status = $5
			FROM claim_renderings WHERE claim_id = $1 AND revision = $2 AND locale = $3`,
			c.ClaimID, c.Revision, c.Locale, c.Text, c.ReviewStatus).Scan(&matches)
		if err != nil {
			return dbError("read existing claim rendering", err)
		}
		if !matches {
			return errClaimConflict
		}
	}
	_, err = tx.Exec(ctx, `
		INSERT INTO bundle_claim_renderings (bundle_id, claim_id, claim_revision, locale)
		VALUES ($1, $2, $3, $4)`, bundle, c.ClaimID, c.Revision, c.Locale)
	return dbError("record bundle claim rendering membership", err)
}

// Activate swaps the singleton pointer to an already imported release.
func Activate(ctx context.Context, conn *pgx.Conn, releaseID string) error {
	tag, err := conn.Exec(ctx, `
		INSERT INTO active_bundle (id, bundle_id)
		SELECT 1, bundle_id FROM bundles WHERE release_id = $1
		ON CONFLICT (id) DO UPDATE SET bundle_id = EXCLUDED.bundle_id`, releaseID)
	if err != nil {
		return dbError("activate release", err)
	}
	if tag.RowsAffected() != 1 {
		return errors.New("release has not been imported")
	}
	return nil
}

func dbError(operation string, err error) error {
	if err == nil {
		return nil
	}
	// PostgreSQL error messages and details may contain row contents.
	if pgErr, ok := errors.AsType[*pgconn.PgError](err); ok {
		return fmt.Errorf("%s failed (SQLSTATE %s, constraint %s)", operation, pgErr.Code, pgErr.ConstraintName)
	}
	return fmt.Errorf("%s failed", operation)
}
