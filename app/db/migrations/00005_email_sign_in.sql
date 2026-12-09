-- +goose Up
-- Email and password sign-in. A users row is created only after its email is proven by a code,
-- so every row's email is verified, whichever method created it.
ALTER TABLE users ALTER COLUMN google_sub DROP NOT NULL;
ALTER TABLE users ADD COLUMN password_hash text CHECK (password_hash IS NULL OR length(password_hash) BETWEEN 1 AND 255);
ALTER TABLE users ADD CONSTRAINT users_sign_in_method CHECK (google_sub IS NOT NULL OR password_hash IS NOT NULL);
-- One account per address: a Google sign-in and an email sign-up with the same address are the same person.
CREATE UNIQUE INDEX users_email_key ON users (lower(email));

-- One pending code per address and purpose. Only a keyed hash of the code is stored; a sign-up keeps the
-- chosen name and password hash here until the code is entered.
CREATE TABLE auth_codes (
    email text NOT NULL CHECK (length(email) BETWEEN 3 AND 320 AND email = lower(email)),
    purpose text NOT NULL CHECK (purpose IN ('sign_up', 'reset')),
    code_hash bytea NOT NULL CHECK (length(code_hash) = 32),
    name text NOT NULL DEFAULT '' CHECK (length(name) <= 200),
    password_hash text CHECK (password_hash IS NULL OR length(password_hash) BETWEEN 1 AND 255),
    attempts integer NOT NULL DEFAULT 0 CHECK (attempts >= 0),
    created_at timestamptz NOT NULL DEFAULT now(),
    expires_at timestamptz NOT NULL,
    PRIMARY KEY (email, purpose)
);

-- +goose Down
DROP TABLE auth_codes;
DROP INDEX users_email_key;
-- Accounts that can only sign in with a password cannot exist without this migration.
DELETE FROM users WHERE google_sub IS NULL;
ALTER TABLE users DROP CONSTRAINT users_sign_in_method;
ALTER TABLE users DROP COLUMN password_hash;
ALTER TABLE users ALTER COLUMN google_sub SET NOT NULL;
