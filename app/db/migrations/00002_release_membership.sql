-- +goose Up
ALTER TABLE rules RENAME COLUMN bundle_id TO introduced_in_bundle_id;

CREATE TABLE bundle_rules (
    bundle_id text NOT NULL REFERENCES bundles (bundle_id),
    rule_id text NOT NULL,
    rule_revision integer NOT NULL,
    PRIMARY KEY (bundle_id, rule_id, rule_revision),
    CONSTRAINT bundle_rules_one_revision UNIQUE (bundle_id, rule_id),
    FOREIGN KEY (rule_id, rule_revision) REFERENCES rules (rule_id, revision)
);

INSERT INTO bundle_rules (bundle_id, rule_id, rule_revision)
SELECT introduced_in_bundle_id, rule_id, revision FROM rules;

ALTER TABLE bundle_provisions
    ADD COLUMN retrieved_at timestamptz,
    ADD COLUMN valid_from date,
    ADD COLUMN valid_until_exclusive date,
    ADD COLUMN validity_reviewed boolean,
    ADD COLUMN validity_provenance text,
    ADD COLUMN reviewed boolean;

UPDATE bundle_provisions bp
SET retrieved_at = p.retrieved_at,
    valid_from = p.valid_from,
    valid_until_exclusive = p.valid_until_exclusive,
    validity_reviewed = p.validity_reviewed,
    validity_provenance = p.validity_provenance,
    reviewed = p.reviewed
FROM provision_versions p
WHERE p.provision_version_id = bp.provision_version_id;

ALTER TABLE bundle_provisions
    ALTER COLUMN retrieved_at SET NOT NULL,
    ALTER COLUMN validity_reviewed SET NOT NULL,
    ALTER COLUMN validity_provenance SET NOT NULL,
    ALTER COLUMN reviewed SET NOT NULL,
    ADD CONSTRAINT bundle_provisions_valid_interval CHECK (valid_from < valid_until_exclusive),
    ADD CONSTRAINT bundle_provisions_validity_provenance CHECK (
        validity_provenance IN ('reviewer_manual', 'act_entry_into_force', 'edition_history', 'unknown')
    );

ALTER TABLE provision_versions
    DROP COLUMN bundle_id,
    DROP COLUMN retrieved_at,
    DROP COLUMN valid_from,
    DROP COLUMN valid_until_exclusive,
    DROP COLUMN validity_reviewed,
    DROP COLUMN validity_provenance,
    DROP COLUMN reviewed;

ALTER TABLE claim_renderings
    ADD COLUMN revision integer NOT NULL DEFAULT 1 CHECK (revision > 0),
    DROP CONSTRAINT claim_renderings_pkey,
    ADD PRIMARY KEY (claim_id, revision, locale);

CREATE TABLE bundle_claim_renderings (
    bundle_id text NOT NULL REFERENCES bundles (bundle_id),
    claim_id text NOT NULL,
    claim_revision integer NOT NULL,
    locale text NOT NULL,
    PRIMARY KEY (bundle_id, claim_id, locale),
    FOREIGN KEY (claim_id, claim_revision, locale) REFERENCES claim_renderings (claim_id, revision, locale)
);

INSERT INTO bundle_claim_renderings (bundle_id, claim_id, claim_revision, locale)
SELECT DISTINCT r.introduced_in_bundle_id, c.claim_id, c.revision, c.locale
FROM rules r
JOIN claim_renderings c ON c.claim_id = ANY(r.permitted_claim_ids) AND c.locale = ANY(r.locales);

-- +goose Down
-- +goose StatementBegin
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM bundle_rules GROUP BY rule_id, rule_revision HAVING count(*) > 1) THEN
        RAISE EXCEPTION 'cannot downgrade shared rule memberships';
    END IF;
    IF EXISTS (
        SELECT 1 FROM (
            SELECT DISTINCT provision_version_id, retrieved_at, valid_from, valid_until_exclusive,
                validity_reviewed, validity_provenance, reviewed
            FROM bundle_provisions
        ) sites
        GROUP BY provision_version_id HAVING count(*) > 1
    ) THEN
        RAISE EXCEPTION 'cannot downgrade distinct bundle review states or retrieval times';
    END IF;
    IF EXISTS (SELECT 1 FROM claim_renderings WHERE revision <> 1) THEN
        RAISE EXCEPTION 'cannot downgrade versioned claim renderings';
    END IF;
END;
$$;
-- +goose StatementEnd

DROP TABLE bundle_claim_renderings;

ALTER TABLE claim_renderings
    DROP CONSTRAINT claim_renderings_pkey,
    DROP COLUMN revision,
    ADD PRIMARY KEY (claim_id, locale);

ALTER TABLE provision_versions
    ADD COLUMN bundle_id text REFERENCES bundles (bundle_id),
    ADD COLUMN retrieved_at timestamptz,
    ADD COLUMN valid_from date,
    ADD COLUMN valid_until_exclusive date,
    ADD COLUMN validity_reviewed boolean,
    ADD COLUMN validity_provenance text,
    ADD COLUMN reviewed boolean;

WITH oldest_membership AS (
    SELECT DISTINCT ON (bp.provision_version_id) bp.*
    FROM bundle_provisions bp
    JOIN bundles b ON b.bundle_id = bp.bundle_id
    ORDER BY bp.provision_version_id, b.imported_at, bp.bundle_id
)
UPDATE provision_versions p
SET bundle_id = bp.bundle_id,
    retrieved_at = bp.retrieved_at,
    valid_from = bp.valid_from,
    valid_until_exclusive = bp.valid_until_exclusive,
    validity_reviewed = bp.validity_reviewed,
    validity_provenance = bp.validity_provenance,
    reviewed = bp.reviewed
FROM oldest_membership bp
WHERE p.provision_version_id = bp.provision_version_id;

ALTER TABLE provision_versions
    ALTER COLUMN bundle_id SET NOT NULL,
    ALTER COLUMN retrieved_at SET NOT NULL,
    ALTER COLUMN validity_reviewed SET NOT NULL,
    ALTER COLUMN validity_provenance SET NOT NULL,
    ALTER COLUMN reviewed SET NOT NULL,
    ADD CHECK (valid_from < valid_until_exclusive),
    ADD CHECK (validity_provenance IN ('reviewer_manual', 'act_entry_into_force', 'edition_history', 'unknown'));

ALTER TABLE bundle_provisions
    DROP COLUMN retrieved_at,
    DROP COLUMN valid_from,
    DROP COLUMN valid_until_exclusive,
    DROP COLUMN validity_reviewed,
    DROP COLUMN validity_provenance,
    DROP COLUMN reviewed;

DROP TABLE bundle_rules;

ALTER TABLE rules RENAME COLUMN introduced_in_bundle_id TO bundle_id;
