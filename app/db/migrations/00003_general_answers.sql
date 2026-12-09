-- +goose Up
ALTER TABLE decision_events
    ADD COLUMN answer_level text NOT NULL DEFAULT 'guided' CHECK (answer_level IN ('guided', 'general'));

-- +goose Down
-- +goose StatementBegin
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM decision_events WHERE answer_level <> 'guided') THEN
        RAISE EXCEPTION 'cannot downgrade recorded general answers';
    END IF;
END;
$$;
-- +goose StatementEnd

ALTER TABLE decision_events DROP COLUMN answer_level;
