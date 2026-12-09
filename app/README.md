# Huquqim AI by Cognivo Inc.

Huquqim AI is a mobile-first legal self-help app for people in Uzbekistan. The first two journeys cover unpaid or partially paid wages and defective purchases. Go owns the public decision and its citations. PostgreSQL holds rules and canonical evidence, and the optional private ML service proposes facts.

The Next.js mobile guide calls the Go API directly. The offline release importer loads the ML fixture and the draft demo into PostgreSQL.

## Toolchain

| Component | Version |
| --- | --- |
| Go | `1.27.4` |
| golangci-lint | `v2.15.0` |
| pgx, goose, Go JSON Schema validator | `v5.13.0`, `v3.30.2`, `github.com/santhosh-tekuri/jsonschema/v6` at `v6.0.3` |
| Node and npm | `26.7.0`, npm with `web/package-lock.json` |
| Next.js and React | `16.4.6`, `19.3.1` |
| TypeScript and ESLint | `7.0.2` CLI, `6.0.3` compiler API for tooling, ESLint `10.16.0` |
| Vitest and Playwright | `5.1.2`, `1.65.2` |
| Testing Library | `@testing-library/react@16.3.3`, `@testing-library/user-event@14.6.14`, `@testing-library/jest-dom@8.0.0` |
| jsdom | `31.0.1` |
| PostgreSQL | `postgres:18.7-alpine3.24` |

## Checks

```sh
npm ci --prefix web
make check
make contracts-verify
```

`make check` builds Go and Next.js, runs Go vet, golangci-lint and race-enabled tests, runs ESLint, TypeScript and the Vitest runner, and validates the Compose configuration. It requires the Docker Compose CLI. The fixture hashes are checked from raw bytes against the release manifest. Source verification also runs when the sibling ML checkout is present, as described in [ML contract provenance](contracts/SOURCE.md).

The Go HTTP tests generate the response fixtures used by Vitest. Regenerate them and review the diff when the wire contract changes.

```sh
cd api
go test ./internal/httpapi -run '^TestWebGuideFixtures$' -update
```

## Local development

From the repository root, create `.env` from the example.

```sh
test -e .env || cp .env.example .env
```

Set `POSTGRES_PASSWORD` and update the credentials in `DATABASE_URL` to match. URL-encode password characters that have special meaning in a URL. Then start PostgreSQL.

```sh
docker compose --env-file .env -f db/docker-compose.yml up -d --wait postgres
```

Run migrations, validate both releases, then import and activate the draft demo. Start in the repository root with a running local PostgreSQL instance.

```sh
set -a
. ./.env
set +a
cd api
go run github.com/pressly/goose/v3/cmd/goose@v3.30.2 -dir ../db/migrations postgres "$DATABASE_URL" up
go run ./cmd/importer validate ../contracts/fixtures/release
go run ./cmd/importer validate ../db/releases/demo-draft-r1
go run ./cmd/importer import ../db/releases/demo-draft-r1
go run ./cmd/importer activate demo-draft-r1
TEST_DATABASE_URL="$DATABASE_URL" go test -race -count=1 -v ./...
```

`validate` works without a database. `import` validates the entire release before connecting and preserves an existing bundle when the manifest SHA-256 matches. `activate` swaps the single active pointer. The test database role needs permission to create a schema for the up/down/up and importer checks. CI supplies an isolated PostgreSQL service for those checks.

Release v1 keeps the existing four payload names. Go-owned rules carry span references and localized claim renderings in `rules.jsonl`. `SOURCE.md` is optional provenance metadata and the manifest governs the payload bytes. The draft demo and its evidence await [counsel review](docs/phase-2-decisions-needing-counsel.md).

Rule versions, provision versions, and claim renderings can belong to several bundles. Provision review state, validity, and retrieval time are stored per bundle. Claim renderings have independent revisions, and each release pins one revision per claim across its locales.

### Guide API and Analyze stub

After importing and activating the draft demo, run the API from the repository root in one terminal. Keep the same state key across restarts if you need to preserve sessions.

```sh
set -a
. ./.env
set +a
export STATE_TOKEN_KEY="$(openssl rand -base64 32)"
export ALLOW_DRAFT_RULES=true COOKIE_SECURE=false
export ALLOWED_ORIGIN=http://localhost:3000 LISTEN_ADDR=localhost:8080
export ANALYZE_URL=http://127.0.0.1:8081 ANALYZE_TOKEN=local-demo-only
# Set up Google, email (below) or both in .env, or skip sign-in locally:
export REQUIRE_SIGN_IN=false
cd api
go run ./cmd/api
```

For email sign-in, start Mailpit with `docker compose --env-file .env -f db/docker-compose.yml --profile mail up -d mailpit` and set `EMAIL_SIGN_IN=true` with the `.env.example` mail values. Codes then appear at http://127.0.0.1:8025 instead of anyone's inbox.

Run the stub in a second terminal from the repository root. Omit the `ANALYZE_URL` value in the API terminal to use keyword extraction alone. The stub accepts `--delay=1s` or `--fail=500|invalid-json|refuse` individually. `--fail=refuse` exits without opening a listener.

```sh
cd api
ANALYZE_TOKEN=local-demo-only go run ./cmd/analyzestub --addr=127.0.0.1:8081
```

```sh
jar=$(mktemp)
curl -sS -c "$jar" -b "$jar" http://localhost:8080/v1/guide \
  -H 'Origin: http://localhost:3000' -H 'Content-Type: application/json' \
  --data '{"message":"Oktabr oyligimning yarmini oldim.","answer_locale":"uz_latn","actions":[],"state_token":null}'
rm -f "$jar"
```

Keep the cookie jar for subsequent turns and pass the returned `state_token` in the next JSON body. `/healthz` checks liveness and `/readyz` checks the database connection, the schema version and the active bundle.

| API environment | Value or default |
| --- | --- |
| `DATABASE_URL` | Required PostgreSQL connection string |
| `STATE_TOKEN_KEY` | Required base64 encoding of exactly 32 random bytes. Keep it fixed across restarts: it seals sessions, open cases and emailed codes |
| `STATE_TOKEN_KEY_PREVIOUS` | Empty. During a key change, the old `STATE_TOKEN_KEY`; what it sealed still opens, and everything new uses the current key |
| `ALLOWED_ORIGIN` | Required exact web origin, such as `http://localhost:3000` |
| `COOKIE_SECURE` | `true`. Set `false` for plain HTTP loopback development only |
| `ALLOW_DRAFT_RULES` | `false`. Set `true` for the draft demo |
| `ANALYZE_URL`, `ANALYZE_TOKEN` | An empty URL disables Analyze. A configured URL requires a bearer token |
| `LISTEN_ADDR` | `127.0.0.1:8080` |
| `STATE_TOKEN_TTL` | `30m` |
| `REQUIRE_SIGN_IN` | `true`. The guide then requires sign-in, with Google (all three `GOOGLE_*` values), email (`EMAIL_SIGN_IN=true`) or both. Set `false` only for local runs |
| `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, `GOOGLE_REDIRECT_URL` | Set together or not at all. The redirect URL is the API's `/v1/auth/google/callback`, and must be `https` unless `COOKIE_SECURE=false` |
| `EMAIL_SIGN_IN` | `false`. `true` adds email and password accounts, confirmed by a 6-digit code, and requires `SMTP_ADDR` and `MAIL_FROM` |
| `SMTP_ADDR`, `SMTP_USERNAME`, `SMTP_PASSWORD`, `MAIL_FROM` | `host:port` of the mail server; port 465 uses TLS, other ports must offer STARTTLS unless the host is loopback. Username and password are set together or not at all. `MAIL_FROM` is an address such as `Huquqim AI <no-reply@example.uz>` |
| `GENERAL_ANSWERS` | `false`. `true` enables general answers and requires `ANALYZE_URL`. The web build reads the same variable |
| `GUIDED_ANSWERS` | `true`. `false` turns the wages and purchase journeys off so every question gets a general answer; it requires `GENERAL_ANSWERS=true`. The web build reads the same variable, so the landing page drops the guided promises too |
| `GENERATE_TIMEOUT` | `12s`, between `1s` and `1m`. Generate is called at `/internal/v1/generate` on the `ANALYZE_URL` host |
| `SESSION_RATE_PER_MINUTE`, `IP_RATE_PER_MINUTE` | `30` and `120` |

### Google sign-in

Create an OAuth client of type *Web application* in Google Cloud Console and add `http://localhost:8080/v1/auth/google/callback` as an authorized redirect URI (add the production callback separately). The consent screen needs only the `openid`, `email` and `profile` scopes. Put the client ID and secret in `.env`, never in Git.

The API runs the authorization code flow with PKCE at `/v1/auth/google/start` and `/callback`, checks the ID token's issuer, audience, expiry, nonce and `email_verified`, stores the Google account ID, email and name in `users`, and sets an encrypted HttpOnly `huquqim_auth` cookie valid for seven days. `GET /v1/me` tells the web app whether sign-in is required and who is signed in; `POST /v1/auth/logout` clears the cookie. The web and API origins must be on the same site (as `localhost:3000` and `localhost:8080` are) so the Strict session cookie reaches the API. Read the launch blocker on personal data in `PRODUCT.md` before hosting the database.

### General answers (behind `GENERAL_ANSWERS`)

General answers need a release whose `related_corpus.jsonl` holds the LexUZ core articles. Build it locally from a `huquqim-ai-data` snapshot; the output stays out of Git under `db/releases/local/`. Point the ML index at the same directory so Go and ML retrieve from identical text.

```sh
cd api
go run ./cmd/releasebuild \
  -corpus ../../huquqim-ai-data/lexuz/core/sha256-6a8afa345528c5bbbc1ad9b002b317b633942c461c6b9a319ace694bf28b8e8b/provisions.jsonl
go run ./cmd/importer import ../db/releases/local/demo-draft-r2
go run ./cmd/importer activate demo-draft-r2
```

The builder keeps the reviewed provisions, rules and channels of `demo-draft-r1` and adds the other 2,180 corpus rows as unreviewed related corpus, which rules can never cite. For a local demo without the ML service, serve keyword retrieval and a deterministic Generate stub over the same rows, then start the API and web app with `GENERAL_ANSWERS=true`:

```sh
ANALYZE_TOKEN=local-demo-only go run ./cmd/analyzestub --generate \
  --corpus=../db/releases/local/demo-draft-r2/related_corpus.jsonl
```

The stub asks one follow-up for questions under five words, raises the `court`, `criminal` or `dismissal` flag on matching words, and otherwise quotes the first sentence of the best-matching article. Its answers demonstrate the flow and are not legal content.

### Mobile guide

From the repository root in a separate terminal, install the locked dependencies and start the web app.

```sh
npm ci --prefix web
NEXT_PUBLIC_API_BASE_URL=http://localhost:8080 npm --prefix web run dev -- --hostname localhost --port 3000
```

Open `http://localhost:3000`. Use `localhost` for both browser origins so the SameSite=Strict session cookie accompanies credentialed requests. The browser sends guide input directly to the Go API over POST and holds the returned state token in React memory. Production builds require `NEXT_PUBLIC_API_BASE_URL` and bundle its value into the browser client. `make check` and CI pass `http://localhost:8080` for verification.

Build with the API origin the browser will use in that deployment.

```sh
NEXT_PUBLIC_API_BASE_URL=https://api.example.com npm --prefix web run build
```

The static App Router shell uses inline bootstrap scripts, so its CSP allows inline scripts. Development also permits eval for Next.js tooling. Styles load from the web origin under `style-src 'self'`. The Playwright end-to-end tests are planned for Phase 5.

### Deployment

Run the migrations before starting a new API version, from `api/`: `go run github.com/pressly/goose/v3/cmd/goose@v3.30.2 -dir ../db/migrations postgres "$DATABASE_URL" up`. The API exits with `schema_behind` when the database is missing a migration it needs, and `/readyz` fails if one is rolled back while it runs.

To change `STATE_TOKEN_KEY` without signing everyone out, set `STATE_TOKEN_KEY_PREVIOUS` to the old value and `STATE_TOKEN_KEY` to a new one (`openssl rand -base64 32`), then restart. Keep the previous key for 7 days, the session lifetime, then remove it and restart. Open cases (30 minutes) and emailed codes (10 minutes) expire well within that window. If the old key may have leaked, replace it without setting `STATE_TOKEN_KEY_PREVIOUS`, which ends every session at once.

Sign-in works only when the browser sends the session cookie back to the API, so check these together for each deployment.

- Serve the web app and the API from the same registrable domain, such as `app.example.uz` and `api.example.uz`. The session cookie is `SameSite=Strict`, and a browser drops it on requests from a different site.
- Serve both over `https` and keep `COOKIE_SECURE=true`. The cookie is then named `__Host-huquqim_auth`.
- Set `ALLOWED_ORIGIN` to the exact web origin, for example `https://app.example.uz`, without a trailing slash.
- Set `GOOGLE_REDIRECT_URL` to `https://api.example.uz/v1/auth/google/callback` and register the same URL in Google Cloud Console.
- Build the web app with `NEXT_PUBLIC_API_BASE_URL=https://api.example.uz`.
- With email sign-in, use an SMTP provider allowed to handle people's addresses under PRODUCT.md, and publish SPF, DKIM and DMARC for the `MAIL_FROM` domain so codes are not filed as spam.
- Codes are mailed after the API replies, so the page shows "code sent" even when mail fails. At startup the API connects and signs in to the mail server and logs `mail_check_failed` if it can't; each failed message logs `mail_send_failed`. Neither log line names the address. After setting up mail, test a real sign-up, and alert on both codes before launch.

After Google accepts a sign-in, the API redirects to `/guide?sign_in=ok`. If `/v1/me` still reports a signed-out visitor, the guide doesn't send the person back to Google. It says that the browser didn't keep the sign-in instead. That message usually means the two origins are on different sites or the browser blocks cookies for the site.

See the [ML contract issues](docs/contract-issues.md) for the integration gaps to resolve before a demo with the real ML service.
