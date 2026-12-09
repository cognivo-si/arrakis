-- +goose Up
CREATE TABLE bundles (
    bundle_id text PRIMARY KEY CHECK (bundle_id ~ '^[0-9a-f]{64}$'),
    release_id text NOT NULL UNIQUE,
    environment text NOT NULL CHECK (environment IN ('fixture', 'reviewed')),
    manifest_sha256 text NOT NULL CHECK (manifest_sha256 ~ '^[0-9a-f]{64}$'),
    created_at timestamptz NOT NULL,
    imported_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE active_bundle (
    id smallint PRIMARY KEY DEFAULT 1 CHECK (id = 1),
    bundle_id text NOT NULL REFERENCES bundles (bundle_id)
);

CREATE TABLE provision_versions (
    provision_version_id text PRIMARY KEY,
    bundle_id text NOT NULL REFERENCES bundles (bundle_id),
    official_act_id text NOT NULL,
    act_title text NOT NULL,
    article_locator text NOT NULL,
    source_language text NOT NULL CHECK (source_language IN ('uz_latn', 'uz_cyrl', 'ru', 'en')),
    source_url text NOT NULL CHECK (source_url LIKE 'https://%'),
    source_text text NOT NULL CHECK (char_length(source_text) > 0),
    source_text_sha256 text NOT NULL CHECK (source_text_sha256 ~ '^[0-9a-f]{64}$'),
    retrieved_at timestamptz NOT NULL,
    valid_from date,
    valid_until_exclusive date,
    validity_reviewed boolean NOT NULL,
    validity_provenance text NOT NULL CHECK (
        validity_provenance IN ('reviewer_manual', 'act_entry_into_force', 'edition_history', 'unknown')
    ),
    reviewed boolean NOT NULL,
    CHECK (valid_from < valid_until_exclusive)
);

-- +goose StatementBegin
CREATE FUNCTION protect_provision_text() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF NEW.source_text IS DISTINCT FROM OLD.source_text
        OR NEW.source_text_sha256 IS DISTINCT FROM OLD.source_text_sha256 THEN
        RAISE EXCEPTION 'provision source text is immutable' USING ERRCODE = '23514';
    END IF;
    RETURN NEW;
END;
$$;
-- +goose StatementEnd

CREATE TRIGGER provision_text_immutable
    BEFORE UPDATE OF source_text, source_text_sha256 ON provision_versions
    FOR EACH ROW EXECUTE FUNCTION protect_provision_text();

-- A provision version keeps its original bundle and may appear in later releases.
CREATE TABLE bundle_provisions (
    bundle_id text NOT NULL REFERENCES bundles (bundle_id),
    provision_version_id text NOT NULL REFERENCES provision_versions (provision_version_id),
    is_related boolean NOT NULL,
    PRIMARY KEY (bundle_id, provision_version_id)
);

CREATE TABLE spans (
    span_id text PRIMARY KEY,
    provision_version_id text NOT NULL REFERENCES provision_versions (provision_version_id),
    start_cp integer NOT NULL,
    end_cp integer NOT NULL,
    quote text NOT NULL,
    quote_sha256 text NOT NULL CHECK (quote_sha256 ~ '^[0-9a-f]{64}$'),
    CHECK (0 <= start_cp AND start_cp < end_cp),
    CHECK (char_length(quote) >= 10),
    CHECK (span_id = provision_version_id || '#cp:' || start_cp || ':' || end_cp)
);

CREATE TABLE rules (
    rule_id text NOT NULL CHECK (rule_id ~ '^[A-Za-z0-9_-]{1,64}$'),
    revision integer NOT NULL CHECK (revision > 0),
    bundle_id text NOT NULL REFERENCES bundles (bundle_id),
    journey text NOT NULL CHECK (journey IN ('wages', 'purchase')),
    status text NOT NULL CHECK (status IN ('draft', 'approved', 'withdrawn')),
    fact_predicates jsonb NOT NULL CHECK (jsonb_typeof(fact_predicates) = 'array'),
    required_facts text[] NOT NULL,
    date_basis text,
    permitted_claim_ids text[] NOT NULL,
    next_action_id text NOT NULL,
    locales text[] NOT NULL CHECK (locales <@ ARRAY['uz_latn', 'uz_cyrl', 'ru']::text[]),
    risk text NOT NULL CHECK (risk IN ('normal', 'professional_help')),
    PRIMARY KEY (rule_id, revision)
);

CREATE TABLE rule_evidence_groups (
    rule_id text NOT NULL,
    rule_revision integer NOT NULL,
    group_no integer NOT NULL CHECK (group_no > 0),
    span_id text NOT NULL REFERENCES spans (span_id),
    PRIMARY KEY (rule_id, rule_revision, group_no, span_id),
    FOREIGN KEY (rule_id, rule_revision) REFERENCES rules (rule_id, revision)
);

CREATE TABLE claim_renderings (
    claim_id text NOT NULL,
    locale text NOT NULL CHECK (locale IN ('uz_latn', 'uz_cyrl', 'ru')),
    text text NOT NULL CHECK (char_length(text) > 0),
    review_status text NOT NULL CHECK (review_status IN ('draft', 'approved')),
    PRIMARY KEY (claim_id, locale)
);

CREATE TABLE referral_channels (
    bundle_id text NOT NULL REFERENCES bundles (bundle_id),
    channel_id text NOT NULL,
    kind text NOT NULL CHECK (kind IN ('phone', 'website')),
    destination text NOT NULL,
    labels jsonb NOT NULL CHECK (jsonb_typeof(labels) = 'object'),
    PRIMARY KEY (bundle_id, channel_id),
    CHECK ((kind = 'phone' AND destination ~ '^\+[1-9][0-9]{6,14}$')
        OR (kind = 'website' AND destination LIKE 'https://%'))
);

CREATE TABLE withdrawals (
    withdrawal_id uuid PRIMARY KEY,
    target_kind text NOT NULL CHECK (target_kind IN ('rule', 'provision_version', 'span', 'claim')),
    target_id text NOT NULL,
    reason_code text NOT NULL CHECK (reason_code ~ '^[a-z0-9_]{1,64}$'),
    withdrawn_at timestamptz NOT NULL
);

CREATE INDEX withdrawals_target_idx ON withdrawals (target_kind, target_id);

CREATE TABLE decision_events (
    request_id uuid PRIMARY KEY,
    bundle_id text REFERENCES bundles (bundle_id) CHECK (bundle_id ~ '^[0-9a-f]{64}$'),
    journey text CHECK (journey IN ('wages', 'purchase')),
    state text NOT NULL CHECK (state IN ('professional_help', 'clarify', 'guide', 'limited', 'unavailable')),
    rule_id text CHECK (rule_id ~ '^[A-Za-z0-9_-]{1,64}$'),
    rule_revision integer,
    reason_code text NOT NULL CHECK (reason_code ~ '^[a-z0-9_]{1,64}$'),
    latency_ms integer NOT NULL CHECK (latency_ms >= 0),
    fallback text NOT NULL CHECK (fallback IN ('none', 'analyze_timeout', 'analyze_error', 'analyze_off')),
    created_at timestamptz NOT NULL DEFAULT now(),
    FOREIGN KEY (rule_id, rule_revision) REFERENCES rules (rule_id, revision) MATCH FULL
);

-- +goose Down
DROP TABLE decision_events;
DROP TABLE withdrawals;
DROP TABLE referral_channels;
DROP TABLE claim_renderings;
DROP TABLE rule_evidence_groups;
DROP TABLE rules;
DROP TABLE spans;
DROP TABLE bundle_provisions;
DROP TABLE provision_versions;
DROP FUNCTION protect_provision_text();
DROP TABLE active_bundle;
DROP TABLE bundles;
