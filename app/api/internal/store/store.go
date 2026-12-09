package store

import (
	"context"
	"errors"
	"fmt"
	"regexp"
	"time"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgconn"
	"github.com/jackc/pgx/v5/pgxpool"

	"github.com/sunnakh/huquqim-app/api/internal/auth"
	"github.com/sunnakh/huquqim-app/api/internal/engine"
)

type Store struct{ pool *pgxpool.Pool }

func New(pool *pgxpool.Pool) *Store { return &Store{pool: pool} }

var uuidPattern = regexp.MustCompile(`^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$`)

// UpsertGoogleUser records a Google sign-in and returns the person's stable user ID. Google has verified the
// address, so a first Google sign-in joins an email account with the same address instead of creating a second one.
func (s *Store) UpsertGoogleUser(ctx context.Context, subject, email, name string) (string, error) {
	tx, err := s.pool.Begin(ctx)
	if err != nil {
		return "", err
	}
	defer func() { _ = tx.Rollback(ctx) }()
	var id string
	// The address follows Google unless another account already holds it.
	err = tx.QueryRow(ctx, `
		UPDATE users SET name = $3, last_seen_at = now(),
			email = CASE WHEN EXISTS (SELECT 1 FROM users other WHERE lower(other.email) = lower($2) AND other.user_id <> users.user_id)
				THEN users.email ELSE $2 END
		WHERE google_sub = $1 RETURNING user_id::text`, subject, email, name).Scan(&id)
	if errors.Is(err, pgx.ErrNoRows) {
		err = tx.QueryRow(ctx, `
			UPDATE users SET google_sub = $1, last_seen_at = now(), name = CASE WHEN name = '' THEN $3 ELSE name END
			WHERE lower(email) = lower($2) AND google_sub IS NULL RETURNING user_id::text`, subject, email, name).Scan(&id)
	}
	if errors.Is(err, pgx.ErrNoRows) {
		err = tx.QueryRow(ctx, `INSERT INTO users (google_sub, email, name) VALUES ($1, $2, $3) RETURNING user_id::text`,
			subject, email, name).Scan(&id)
	}
	if err != nil {
		return "", err
	}
	return id, tx.Commit(ctx)
}

// FindByEmail returns the account for a lower-cased address and its password hash, empty when it has none.
func (s *Store) FindByEmail(ctx context.Context, email string) (string, string, bool, error) {
	var id, hash string
	err := s.pool.QueryRow(ctx, `SELECT user_id::text, coalesce(password_hash, '') FROM users WHERE lower(email) = $1`,
		email).Scan(&id, &hash)
	if errors.Is(err, pgx.ErrNoRows) {
		return "", "", false, nil
	}
	return id, hash, err == nil, err
}

// CreateEmailUser creates a password account, or sets the password on the account that already holds the address.
func (s *Store) CreateEmailUser(ctx context.Context, email, name, hash string) (string, error) {
	var id string
	err := s.pool.QueryRow(ctx, `
		INSERT INTO users (email, name, password_hash) VALUES ($1, $2, $3)
		ON CONFLICT ((lower(email))) DO UPDATE SET password_hash = EXCLUDED.password_hash, last_seen_at = now(),
			name = CASE WHEN users.name = '' THEN EXCLUDED.name ELSE users.name END
		RETURNING user_id::text`, email, name, hash).Scan(&id)
	return id, err
}

func (s *Store) SetPassword(ctx context.Context, id, hash string) error {
	_, err := s.pool.Exec(ctx, `UPDATE users SET password_hash = $2, last_seen_at = now() WHERE user_id = $1::uuid`, id, hash)
	return err
}

// SaveCode replaces the pending code for an address and purpose, unless the current one is newer than notBefore.
// Expired codes from every address are removed on the way.
func (s *Store) SaveCode(ctx context.Context, c auth.Code, notBefore time.Time) (bool, error) {
	if _, err := s.pool.Exec(ctx, `DELETE FROM auth_codes WHERE expires_at < $1`, c.Created); err != nil {
		return false, err
	}
	var hash *string
	if c.PasswordHash != "" {
		hash = &c.PasswordHash
	}
	tag, err := s.pool.Exec(ctx, `
		INSERT INTO auth_codes (email, purpose, code_hash, name, password_hash, created_at, expires_at)
		VALUES ($1, $2, $3, $4, $5, $6, $7)
		ON CONFLICT (email, purpose) DO UPDATE SET code_hash = EXCLUDED.code_hash, name = EXCLUDED.name,
			password_hash = EXCLUDED.password_hash, attempts = 0, created_at = EXCLUDED.created_at, expires_at = EXCLUDED.expires_at
		WHERE auth_codes.created_at <= $8`, c.Email, c.Purpose, c.Hash, c.Name, hash, c.Created, c.Expires, notBefore)
	return tag.RowsAffected() == 1, err
}

// UseCode spends one attempt in the same statement that reads the code, so parallel guesses cannot exceed the limit.
func (s *Store) UseCode(ctx context.Context, email, purpose string, now time.Time, maxAttempts int) (auth.Code, bool, error) {
	c := auth.Code{Email: email, Purpose: purpose}
	err := s.pool.QueryRow(ctx, `
		UPDATE auth_codes SET attempts = attempts + 1
		WHERE email = $1 AND purpose = $2 AND expires_at > $3 AND attempts < $4
		RETURNING code_hash, name, coalesce(password_hash, ''), attempts, created_at, expires_at`,
		email, purpose, now, maxAttempts).Scan(&c.Hash, &c.Name, &c.PasswordHash, &c.Attempts, &c.Created, &c.Expires)
	if errors.Is(err, pgx.ErrNoRows) {
		return auth.Code{}, false, nil
	}
	return c, err == nil, err
}

func (s *Store) DeleteCode(ctx context.Context, email, purpose string) error {
	_, err := s.pool.Exec(ctx, `DELETE FROM auth_codes WHERE email = $1 AND purpose = $2`, email, purpose)
	return err
}

// LoadUser returns a signed-in person by user ID; a deleted or unknown ID is not an error.
func (s *Store) LoadUser(ctx context.Context, id string) (auth.User, bool, error) {
	if !uuidPattern.MatchString(id) {
		return auth.User{}, false, nil
	}
	user := auth.User{ID: id, Methods: []string{}}
	var google, password bool
	// Compare as uuid so the primary-key index serves this per-request lookup.
	err := s.pool.QueryRow(ctx, `SELECT email, name, google_sub IS NOT NULL, password_hash IS NOT NULL FROM users WHERE user_id = $1::uuid`,
		id).Scan(&user.Email, &user.Name, &google, &password)
	if errors.Is(err, pgx.ErrNoRows) {
		return auth.User{}, false, nil
	}
	if google {
		user.Methods = append(user.Methods, "google")
	}
	if password {
		user.Methods = append(user.Methods, "email")
	}
	return user, err == nil, err
}

type Event struct {
	RequestID, BundleID string
	Journey             *string
	State               string
	RuleID              *string
	RuleRevision        *int
	ReasonCode          string
	LatencyMS           int64
	Fallback            string
	AnswerLevel         string
}

// SchemaVersion is the newest migration in db/migrations this code reads. A test keeps it in step with the files.
const SchemaVersion = 5

// ErrSchemaBehind means the database has not had every migration this code needs.
var ErrSchemaBehind = errors.New("database schema is behind; run the migrations before starting the API")

// CheckSchema reports ErrSchemaBehind unless migration SchemaVersion is applied. Goose records each up and
// down as a row, so the newest row for that version decides. A database migrated further is fine.
func (s *Store) CheckSchema(ctx context.Context) error {
	var applied bool
	err := s.pool.QueryRow(ctx, `
		SELECT coalesce((SELECT is_applied FROM goose_db_version WHERE version_id = $1 ORDER BY id DESC LIMIT 1), false)`,
		SchemaVersion).Scan(&applied)
	var pgErr *pgconn.PgError
	if errors.As(err, &pgErr) && pgErr.Code == "42P01" {
		// No goose table at all: nothing has been migrated.
		return ErrSchemaBehind
	}
	if err != nil {
		return err
	}
	if !applied {
		return ErrSchemaBehind
	}
	return nil
}

func (s *Store) Ready(ctx context.Context) error {
	if err := s.pool.Ping(ctx); err != nil {
		return err
	}
	if err := s.CheckSchema(ctx); err != nil {
		return err
	}
	var ready bool
	if err := s.pool.QueryRow(ctx, "SELECT EXISTS (SELECT 1 FROM active_bundle WHERE id = 1)").Scan(&ready); err != nil {
		return err
	}
	if !ready {
		return errors.New("no active bundle")
	}
	return nil
}

// LoadSnapshot reads one consistent view of the active bundle.
func (s *Store) LoadSnapshot(ctx context.Context, journey string) (engine.Snapshot, error) {
	tx, err := s.pool.BeginTx(ctx, pgx.TxOptions{IsoLevel: pgx.RepeatableRead, AccessMode: pgx.ReadOnly})
	if err != nil {
		return engine.Snapshot{}, err
	}
	defer func() { _ = tx.Rollback(ctx) }()
	var snap engine.Snapshot
	if err := tx.QueryRow(ctx, `
		SELECT a.bundle_id,b.release_id FROM active_bundle a JOIN bundles b USING (bundle_id)
		WHERE a.id = 1`).Scan(&snap.BundleID, &snap.ReleaseID); err != nil {
		return snap, err
	}
	// A rule-level withdrawal removes a risk rule from this snapshot, allowing
	// normal evaluation. Guide dependencies still get their final live check.
	rules, err := tx.Query(ctx, `
		SELECT r.rule_id,r.revision,r.journey,r.status,r.risk,r.next_action_id,r.fact_predicates,
			r.required_facts,r.permitted_claim_ids,r.locales,r.date_basis
		FROM bundle_rules br JOIN rules r ON (r.rule_id,r.revision) = (br.rule_id,br.rule_revision)
		WHERE br.bundle_id = $1 AND r.status <> 'withdrawn' AND ($2 = '' OR r.journey = $2)
			AND (r.risk <> 'professional_help' OR NOT EXISTS (
				SELECT 1 FROM withdrawals w WHERE w.target_kind = 'rule'
					AND w.target_id IN (r.rule_id, r.rule_id || ':' || r.revision::text)
			))
		ORDER BY r.rule_id`, snap.BundleID, journey)
	if err != nil {
		return snap, err
	}
	snap.Rules, err = pgx.CollectRows(rules, func(row pgx.CollectableRow) (engine.Rule, error) {
		var r engine.Rule
		err := row.Scan(&r.ID, &r.Revision, &r.Journey, &r.Status, &r.Risk, &r.NextActionID, &r.Predicates,
			&r.RequiredFacts, &r.ClaimIDs, &r.Locales, &r.DateBasis)
		return r, err
	})
	if err != nil {
		return snap, err
	}
	index := make(map[string]int, len(snap.Rules))
	for i, r := range snap.Rules {
		index[r.ID] = i
	}
	if err := loadEvidence(ctx, tx, &snap, index); err != nil {
		return snap, err
	}
	if err := loadRenderings(ctx, tx, &snap, index); err != nil {
		return snap, err
	}
	rows, err := tx.Query(ctx, `
		SELECT channel_id,kind,destination,labels FROM referral_channels WHERE bundle_id=$1 ORDER BY channel_id`, snap.BundleID)
	if err != nil {
		return snap, err
	}
	snap.Channels, err = pgx.CollectRows(rows, func(row pgx.CollectableRow) (engine.ChannelRecord, error) {
		var c engine.ChannelRecord
		err := row.Scan(&c.ID, &c.Kind, &c.Destination, &c.Labels)
		return c, err
	})
	if err != nil {
		return snap, err
	}
	return snap, tx.Commit(ctx)
}

func loadEvidence(ctx context.Context, tx pgx.Tx, snap *engine.Snapshot, index map[string]int) error {
	rows, err := tx.Query(ctx, `
		SELECT br.rule_id,g.group_no,s.span_id,p.provision_version_id,s.quote,
			p.source_language,p.act_title,p.article_locator,p.source_url,p.source_text,
			bp.bundle_id IS NOT NULL,COALESCE(bp.reviewed,false),
			COALESCE(bp.validity_reviewed,false),COALESCE(bp.validity_provenance,''),
			bp.valid_from::timestamp AT TIME ZONE 'UTC',bp.valid_until_exclusive::timestamp AT TIME ZONE 'UTC'
		FROM bundle_rules br
		JOIN rule_evidence_groups g ON (g.rule_id,g.rule_revision) = (br.rule_id,br.rule_revision)
		JOIN spans s USING (span_id)
		JOIN provision_versions p ON p.provision_version_id=s.provision_version_id
		LEFT JOIN bundle_provisions bp ON bp.bundle_id=br.bundle_id
			AND bp.provision_version_id=p.provision_version_id AND NOT bp.is_related
		WHERE br.bundle_id=$1
		ORDER BY br.rule_id,g.group_no,s.start_cp,s.span_id`, snap.BundleID)
	if err != nil {
		return err
	}
	defer rows.Close()
	for rows.Next() {
		var id string
		var e engine.Evidence
		if err := rows.Scan(&id, &e.Group, &e.SpanID, &e.ProvisionID, &e.Quote, &e.Language, &e.ActTitle,
			&e.Locator, &e.URL, &e.SourceText, &e.Present, &e.Reviewed, &e.ValidityReviewed,
			&e.ValidityProvenance, &e.ValidFrom, &e.ValidUntil); err != nil {
			return err
		}
		if i, ok := index[id]; ok {
			snap.Rules[i].Evidence = append(snap.Rules[i].Evidence, e)
		}
	}
	return rows.Err()
}

func loadRenderings(ctx context.Context, tx pgx.Tx, snap *engine.Snapshot, index map[string]int) error {
	rows, err := tx.Query(ctx, `
		SELECT br.rule_id,c.claim_id,c.locale,c.text,c.review_status FROM bundle_rules br
		JOIN rules r ON (r.rule_id,r.revision) = (br.rule_id,br.rule_revision)
		JOIN bundle_claim_renderings bcr ON bcr.bundle_id=br.bundle_id
			AND bcr.claim_id=ANY(r.permitted_claim_ids) AND bcr.locale=ANY(r.locales)
		JOIN claim_renderings c ON (c.claim_id,c.revision,c.locale) = (bcr.claim_id,bcr.claim_revision,bcr.locale)
		WHERE br.bundle_id=$1`, snap.BundleID)
	if err != nil {
		return err
	}
	defer rows.Close()
	for rows.Next() {
		var id string
		var c engine.Rendering
		if err := rows.Scan(&id, &c.ClaimID, &c.Locale, &c.Text, &c.ReviewStatus); err != nil {
			return err
		}
		if i, ok := index[id]; ok {
			snap.Rules[i].Renderings = append(snap.Rules[i].Renderings, c)
		}
	}
	return rows.Err()
}

// Withdrawn checks all guide dependencies against the global withdrawal list.
func (s *Store) Withdrawn(ctx context.Context, ruleID string, revision int, spanIDs, provisionIDs, claimIDs []string) (bool, error) {
	var withdrawn bool
	err := s.pool.QueryRow(ctx, `
		SELECT EXISTS (SELECT 1 FROM withdrawals WHERE
			(target_kind='rule' AND target_id=ANY($1::text[])) OR
			(target_kind='span' AND target_id=ANY($2::text[])) OR
			(target_kind='provision_version' AND target_id=ANY($3::text[])) OR
			(target_kind='claim' AND target_id=ANY($4::text[])))`,
		[]string{ruleID, fmt.Sprintf("%s:%d", ruleID, revision)}, spanIDs, provisionIDs, claimIDs).Scan(&withdrawn)
	return withdrawn, err
}

// InsertDecisionEvent persists only bounded decision metadata.
func (s *Store) InsertDecisionEvent(ctx context.Context, event Event) error {
	_, err := s.pool.Exec(ctx, `
		INSERT INTO decision_events (request_id,bundle_id,journey,state,rule_id,rule_revision,reason_code,latency_ms,fallback,answer_level)
		VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10)`,
		event.RequestID, event.BundleID, event.Journey, event.State, event.RuleID, event.RuleRevision,
		event.ReasonCode, event.LatencyMS, event.Fallback, event.AnswerLevel)
	return err
}

// LoadPassages returns canonical text for the candidates that belong to the bundle and are not
// withdrawn, in the order given.
func (s *Store) LoadPassages(ctx context.Context, bundleID string, ids []string) ([]engine.Passage, error) {
	rows, err := s.pool.Query(ctx, `
		SELECT p.provision_version_id,p.act_title,p.article_locator,p.source_language,p.source_text,p.source_url
		FROM bundle_provisions bp JOIN provision_versions p USING (provision_version_id)
		WHERE bp.bundle_id=$1 AND bp.provision_version_id=ANY($2::text[])
		AND NOT EXISTS (SELECT 1 FROM withdrawals w
			WHERE w.target_kind='provision_version' AND w.target_id=p.provision_version_id)`, bundleID, ids)
	if err != nil {
		return nil, err
	}
	found := make(map[string]engine.Passage)
	for rows.Next() {
		var p engine.Passage
		if err := rows.Scan(&p.ID, &p.ActTitle, &p.Locator, &p.Language, &p.Text, &p.URL); err != nil {
			rows.Close()
			return nil, err
		}
		found[p.ID] = p
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}
	passages := []engine.Passage{}
	for _, id := range ids {
		if p, ok := found[id]; ok {
			passages = append(passages, p)
		}
	}
	return passages, nil
}
