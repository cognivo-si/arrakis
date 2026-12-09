# Huquqim AI

Python code for Huquqim AI: it prepares Uzbek legislation from lex.uz, retrieves relevant articles, and checks that generated answers quote the official text exactly. The web app and Go API that serve it live in [`app/`](app/).

## Run the demo (one command)

```bash
make huquqim-ai            # BM25 search
make huquqim-ai HYBRID=1   # BM25 + bge-m3 search (better; needs the one-time index below)
```

This starts LM Studio's Qwen model, Postgres, the ML service, the Go API and the web app, checks each one, and opens <http://localhost:3002>. The first run also builds the law release and the search index (a few minutes). Answers take about 15–25 s on an M-series Mac.

| Command | What it does |
| --- | --- |
| `make huquqim-ai-status` | Show what is running |
| `make huquqim-ai-test` | End-to-end checks (`FULL=1` also sends one real question) |
| `make huquqim-ai-logs` | Follow the ML, API and web logs |
| `make huquqim-ai-stop` | Stop the ML service, API and web app (Postgres and LM Studio keep running) |
| `make huquqim-ai-restart` | Stop, then start again |
| `make huquqim-ai-hybrid-index` | One-time bge-m3 index for `HYBRID=1` (15–40 min; quit LM Studio first) |

### Before the first run

1. Tools: Docker Desktop (running), Go 1.27+, Node.js with npm, [uv](https://docs.astral.sh/uv/), `jq`, and [LM Studio](https://lmstudio.ai/) with `qwen/qwen3.5-9b` downloaded.
2. Data folder (not in Git): `../huquqim-ai-data` next to this repository, or set `HUQUQIM_DATA=/path`. It must contain the LexUZ corpus at `lexuz/broad/sha256-16157a8b…/` (from `broad.zip`) and, for `HYBRID=1`, the bge-m3 model at `models/bge-m3/5617a9f6…/`.
3. Settings: `cp app/.env.example app/.env`, then fill in the Postgres password (in `POSTGRES_PASSWORD` and `DATABASE_URL`), `STATE_TOKEN_KEY` and `ANALYZE_TOKEN` (any long random strings, e.g. `openssl rand -hex 32`).
4. `make install` once, for the Python environment. Web dependencies install automatically on the first `make huquqim-ai`.

### Demo questions that work well

Press "Yangi holat" before each new topic, because a chat keeps its earlier messages as context.

- `Ish beruvchi oktabr oyi uchun ish haqimni toʻlamadi`: a cited answer from the Labor Code
- `kecha kimdir moshinamni oynasini sindirib qochib ketibdi`, then answer the follow-up question: Administrative Code art. 61², Criminal Code art. 173
- `Ijaraga olgan kvartiramdan meni chiqarib yubormoqchi`: follow-up question, then housing articles

Sign-in is off for the demo; `SIGN_IN=true` turns it on (Google sign-in needs `GOOGLE_*` in `app/.env`). Ports: `ML_PORT=8082 API_PORT=8090 WEB_PORT=3002`.

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
make install   # create .venv with runtime, Parquet and dev dependencies
make check     # lint, format check, type check, tests
```

## Layout

| Path | Contents |
| --- | --- |
| `src/huquqim_ml/corpus/` | Capture a lex.uz slice, build a corpus from it, verify it |
| `src/huquqim_ml/retrieval/` | BM25 ranking over a corpus's `search.jsonl` |
| `src/huquqim_ml/analyze/` | Classify questions, extract fact mentions, and return ranked provisions through the CLI |
| `src/huquqim_ml/generate/` | Build `GenerateRequest` payloads from a corpus and BM25 hits |
| `src/huquqim_ml/evaluation/` | Score labeled cases: retrieval coverage, outcomes, gates, report |
| `src/huquqim_ml/contracts/` | JSON Schemas shared with the full-stack project |
| `src/huquqim_ml/common/` | Deterministic file writing, hashing, search-text normalization |
| `src/huquqim_ml/cli.py` | Command line entry point |
| `app/` | Go API (`app/api`), Next.js web app (`app/web`), Postgres migrations (`app/db`); see [`app/README.md`](app/README.md) |
| `demo/` | Scripts behind `make huquqim-ai`: start, stop, status, smoke test |
| `experiments/` | Retrieval comparison, embedder and reranker fine-tuning (`lab_rerank_train.py`) |
| `tests/` | Tests, mirroring the package layout; synthetic fixtures in `tests/factories.py` |

## Data

The legal source is the lex.uz crawl in the sibling `lex_uz_data` repository. Prepared corpora and other data artifacts are kept outside this repository and are never committed.

### Corpora

A corpus spec names the documents to capture, each either the whole main act or a single chapter of it. Specs live in `src/huquqim_ml/corpus/model.py`:

| Spec | Documents | Articles (November 2026 export) |
| --- | --- | --- |
| `wages` | Labor Code chapter 15 (wages) | 29 |
| `core` | Labor Code, Civil Code parts one and two, Family Code, Housing Code, Law on the Protection of Consumer Rights, all in Uzbek Latin | 2,183 |
| `core_ru` | Russian LexUZ counterparts of the six `core` acts | 2,182 |

Capture a spec from the Parquet export and the crawler's raw pages (`<raw>/<last three digits>/<id>.html.gz`), then rebuild it from its own snapshot to confirm that the output is reproducible:

```bash
uv run python -m huquqim_ml.cli prepare --corpus core \
  --source ../lex_uz_data/data/hf_parquet \
  --raw-root ../lex_uz_data/data/raw \
  "$OUT/core"
uv run python -m huquqim_ml.cli rebuild "$OUT/core" "$OUT/core-rebuilt"
diff -rq "$OUT/core" "$OUT/core-rebuilt"   # no output: byte-identical
uv run python -m huquqim_ml.cli verify "$OUT/core"
```

For offline Russian retrieval, use `--corpus core_ru`, write to `$OUT/core_ru`, and pass that directory to `search` or `analyze`. Russian provisions carry their own LexUZ IDs and original Russian text. The November export lacks the Russian locator for Labor Code Article 8¹. The frozen `core` regression fixture uses Uzbek Latin evidence IDs and stays pinned to `core`.

Snapshots are version 2, with one entry per document. Version 1 snapshots, which held one chapter of one document, still rebuild byte for byte. The retained wage corpus `sha256-82fdc692…` is a version 1 snapshot.

A corpus directory contains:

| File | Contents |
| --- | --- |
| `snapshot.json` | The captured rows, the Parquet shard hashes, and each document's raw page hash and download time |
| `provisions.jsonl` | One row per article, valid against the `Provision` contract in `src/huquqim_ml/contracts/` |
| `search.jsonl` | Lowercase search copies with apostrophe variants unified, keyed by `provision_version_id` |
| `manifest.json` | SHA-256 and row count for each file above, and counts of excluded rows |

Each document's `retrieved_at` comes from its raw page's modification time, because the crawler does not yet record download times. Copying the `lex_uz_data` folder resets that time, so a fresh capture from a copy gets a different `retrieved_at`. To get the same corpus, rebuild from the retained snapshot (`rebuild`), not by capturing again.

`source_text` is the exact export text and is never normalized. `valid_from` is each act's entry-into-force date (`validity_provenance: act_entry_into_force`, `validity_reviewed: false`); article-level validity and legal review are still open.

### Search

`search` verifies a corpus against its manifest, builds a BM25 index (k1 = 1.2, b = 0.75) over `search.jsonl` in memory, and prints the top provisions with the corpus manifest hash:

```bash
uv run python -m huquqim_ml.cli search "$CORPUS" "Eng kam ish haqi" --top-k 8
```

Search normalizes apostrophe variants (oʻ, o‘, o’, o`). There is no score threshold, so an unrelated question can still return weak hits.

Pass `--journey wages` or `--journey purchase` to `search` and `search-index` to
restrict candidates to the Labour Code (`-6257288`) or the consumer rights act
(`-4704`) before applying the rank cutoff. Omitted, unknown, and mixed journeys
search the full index. An empty release index returns no candidates. A nonempty
index without a provision for the requested known journey raises an error. BM25
keeps the full index's scoring statistics.

BM25 v2 tries Uzbek Latin transliteration for unlabeled Cyrillic queries unless
the detector is confident they are Russian. Queries with uncertain language
still try Latin, then retry the original tokens if the converted query has no
matching terms. Mixed-script queries keep the existing trigger based on the
letters ў, қ, ғ, and ҳ. Explicit input labels, including those in frozen
evaluations, keep their existing behavior. Document tokenization and quoted
`source_text` are unchanged. [Uzbek Cyrillic correspondence table](https://assets.publishing.service.gov.uk/media/636cda6dd3bf7f16466f478f/TABLE_OF_CORRESPONDENCES_FOR_UZBEK_2022_final.pdf)

`--analyzer` (on `search`, `ask` and `evaluate`) chooses how words become index terms. It applies to documents and questions alike and is recorded in evaluation lineage:

| Analyzer | Effect |
| --- | --- |
| `exact` (default) | Word forms as written, so *muddatda* does not match *muddatlari* |
| `prefix5` | First five characters, so *muddatda* and *muddatlari* both become *mudda* |
| `suffix` | Strips common noun endings, so both become *muddat*. First-person *-im* is kept because it would cut *xodim* (employee) to *xod*, and as a result *haqimni* does not match *haqi* |

On 11 unreviewed draft questions, both stemmers raised coverage@1 from 5/7 to 6/7. They also gave an off-topic car-warranty question 8 hits where `exact` found none: *muddati* (period) now matches wage articles, so the question reaches the model instead of stopping at retrieval. The default stays `exact` until labeled cases can weigh both effects.

The same 11 draft questions on the 2,183-article `core` corpus, with retrieval only:

| Corpus | Analyzer | coverage@1 | coverage@3 | coverage@8 | no hits when unanswerable |
| --- | --- | --- | --- | --- | --- |
| `wages` | `exact` | 0.71 | 1.00 | 1.00 | 0.25 |
| `core` | `exact` | 0.29 | 0.71 | 0.86 | 0.00 |
| `core` | `prefix5` | 0.43 | 0.71 | 1.00 | 0.00 |
| `core` | `suffix` | 0.29 | 0.86 | 0.86 | 0.00 |

Most competing hits come from other chapters of the Labor Code. Off-topic questions now match the related acts, such as the car question matching consumer-rights law and the custody question matching the Family Code. Results on the 29-article corpus therefore overstate retrieval quality.

### Compare journey scoping on a frozen benchmark

Analyze uses single-turn analysis to scope its candidate search. Unknown and
mixed turns search the full corpus. The response's journey still comes from
the topic classifier. To compare turn routing with full-corpus and gold-label
retrieval using BM25, run all three modes on the same frozen development split.

```bash
for scope in none predicted oracle; do
  uv run --locked python -m huquqim_ml.cli evaluate "$CORPUS" "$BENCH/cases.jsonl" \
    "$OUT/journey-$scope" --benchmark "$BENCH" --split dev --retrieval-only \
    --journey-scope "$scope"
done
```

`none` is the default. `predicted` uses the same turn routing as Analyze and
`oracle` uses the gold case label as a routing upper bound. All modes use the
same benchmark input locale for BM25. `report.json` records overall and
per-journey evidence coverage at 1, 5, and 20, plus routing disagreements
with gold labels. Coverage
requires one hit from every evidence group. The candidate list and Generate
handoff follow `--top-k`, while the coverage calculation can inspect rank 20.

Use the separate retrieval experiment for the paired oracle comparison with dense
retrieval in the CUDA environment from the lab runbook.

```bash
python -m experiments.retrieval_vocabulary "$CORPUS" "$BENCH" --oracle-journey \
  --dense-device cuda --dense-model BAAI/bge-m3
```

### Build and search a pinned evidence release

`build-index` reads a v2 evidence release directory. It verifies the manifest, file hashes,
row counts, provision text hashes and review flags before writing separate BM25 term counts
for reviewed provisions and related texts. An omitted related corpus yields an empty index.
The output manifest pins the input manifest digest, analyzer, BM25 revision and both index
checksums. An identical build may reuse the output directory. A conflicting build fails.
Build into a new directory to enable Cyrillic transliteration. Existing
`release-bm25-v1` packages keep their original tokenization when loaded.
Runtime responses for v2 packages report `release-bm25-v2-<analyzer>-query-v4`.
The artifact still records `release-bm25-v2-<analyzer>` in its manifest.

```bash
uv run python -m huquqim_ml.cli build-index tests/fixtures/release "$OUT/index"
uv run python -m huquqim_ml.cli search-index "$OUT/index" fixture-2026-01 reviewed "Fixture consumer act §1"
uv run python -m huquqim_ml.cli search-index "$OUT/index" fixture-2026-01 related "Fixture housing act §7"
```

These fixture queries return `fixture-P1-v1` and `fixture-P3-v1`, respectively.
Both rows contain synthetic text. The development corpus used by `search` and `evaluate`
has a different manifest format.

To pin an index artifact, record the SHA-256 of its `manifest.json` at the
trusted build step. Pass that saved digest to `search-index --manifest-sha256`
for an offline check or set `HUQUQIM_INDEX_MANIFEST_SHA256` for the private
service. The service checks the pin before advertising readiness. Keep the
previous index directory, release ID, and digest together so they can be
restored as a unit. The fixture drill exercises startup rejection and restores
the previous readiness and Analyze responses:

```bash
uv run --locked pytest tests/analyze/test_index_rollback.py
```

### Analyze a question

`analyze` accepts an `AnalyzeRequest` JSON file and returns BM25 candidates as provision IDs and scores. For a local corpus, set `release_id` to `dev-` followed by the full `corpus_manifest_sha256` from `search`. A request for another release fails with `RELEASE_UNAVAILABLE`.

```json
{
  "request_id": "example-1",
  "release_id": "dev-<corpus_manifest_sha256>",
  "question": "Ish haqi qachon to‘lanadi?",
  "locale": "uz_latn",
  "facts": []
}
```

```bash
uv run python -m huquqim_ml.cli analyze "$CORPUS" request.json
```

The optional request field `top_k` accepts 1–20 and defaults to 10. With no matching terms the candidate list is empty.

Analyze classifies the question independently of retrieval using a development phrase list in Uzbek Latin, Uzbek Cyrillic and Russian. For example, “Oyligimning bir qismi tushdi” returns `wages` for both journey and domain. “Как узнать о пособии?” returns journey `other` and domain `benefits`. Unknown or mixed topics return `other`, with an explicit criminal cue taking precedence for the domain. Recognized follow-ups such as “Какие документы нужны?” can inherit the latest user turn’s domain. Only the current question determines the journey and the BM25 query.

Analyze also suggests facts from explicit statements in the current question. In `🙂 qisman to‘landi`, the original characters at offsets `[2, 8)` spell `qisman`, the evidence for `payment_status=partial`. A payment period needs its own evidence. The phrase baseline recognizes seller type, whether a defect was reported, payment status, and explicitly identified ISO dates and periods. It omits fields already supplied (including `null`) and conflicting values. These suggestions require user confirmation. Classification and extraction have synthetic regression coverage. Precision and recall on reviewed questions are unmeasured.

### Run the private Analyze service

From the repository root, use Python 3.12 or 3.13 and `uv`. Build the fixture index
and start Uvicorn on loopback:

```bash
uv run --locked python -m huquqim_ml.cli build-index tests/fixtures/release /tmp/huquqim-fixture-index
HUQUQIM_INDEX_DIR=/tmp/huquqim-fixture-index \
HUQUQIM_RELEASE_ID=fixture-2026-01 \
HUQUQIM_SERVICE_TOKEN=fixture-service-token \
uv run --locked uvicorn huquqim_ml.serve:create_app_from_env --factory \
  --host 127.0.0.1 --port 8081 --no-access-log
```

From a second terminal in the repository root, replay the shared purchase request:

```bash
uv run --locked python -c 'import json, pathlib; fixture = json.loads(pathlib.Path("tests/fixtures/analyze_examples.json").read_bytes()); print(json.dumps(fixture["ml_example"]["request"]))' |
  curl -fsS http://127.0.0.1:8081/internal/v1/analyze \
    -H 'Authorization: Bearer fixture-service-token' -H 'Content-Type: application/json' \
    --data-binary @-
```

Expect HTTP 200, a `purchase` journey, the `fixture-2026-01` release, and an empty
`candidates` array for that fixture. A credentialed `GET /readyz` lists the loaded
release and retrieval revision. Use a service-specific secret outside this local fixture.

Analyze loads the verified related-text index once and returns ranked provision IDs.
Go selects rules and validates citations. A caller can send its remaining budget
in milliseconds as `X-Request-Timeout-Ms`. The service caps the budget at 800 ms,
accepts bodies up to 64 KiB, and admits four concurrent requests per process.
It returns 409 for a release mismatch, 422 for invalid input, 413 for an oversized
body, and 503 when busy or past the deadline.

Analyze and Generate emit one `ml_request_completed` JSON message per handled
request through Uvicorn's application logger. The event records status, error
code, elapsed milliseconds, and the configured release. Analyze adds candidate
count and retrieval revision. Generate adds the configured model and prompt
revisions, returned claim count, and abstention. Go can match the response's
`X-ML-Request-Id` header to the log's service-generated `correlation_id`.
The event excludes question text, facts, passages, claims, caller request IDs,
and credentials. Go owns citation verification and the final decision record.

BM25 is the default retriever. To enable dense or hybrid retrieval, install the
locked `dense` extra, build the release index with `build-index --dense MODEL_DIR`,
and set `HUQUQIM_RETRIEVER` to `dense` or `hybrid`. Give the service the local
BGE-M3 snapshot path in `HUQUQIM_DENSE_MODEL_DIR` and select `cpu` or `cuda` with
`HUQUQIM_DENSE_DEVICE`.

Dense initialization verifies the pinned `pytorch_model.bin` checksum before
loading it from the local snapshot. It sets `HF_HUB_OFFLINE=1` and
`DISABLE_SAFETENSORS_CONVERSION=true` process-wide before importing the model
stack. The serving process loads models from local files only and never
downloads weights. The [lab runbook](experiments/LAB.md#measure-bge-m3-in-the-ml-service-on-windows)
has the build, parity, and timing commands.

### Generate contract

`POST /internal/v1/generate` uses the same service token and release ID as Analyze.
To enable it, set `HUQUQIM_MODEL_BASE_URL` to the model server's OpenAI-compatible
base URL (including `/v1`), `HUQUQIM_MODEL` to its served model name, and
`HUQUQIM_MODEL_REVISION` to the pinned weights revision. `HUQUQIM_MODEL_SERVER`
defaults to `vllm`. Then use the Uvicorn command in the Analyze section.

Go supplies the passages and decides the public outcome. Python applies verifier-v2
to the model reply before returning verified claims, follow-ups, and plan steps.
Responses include `model_revision` in the JSON and `X-Prompt-Version` and
`X-Verifier-Version` in the headers. Empty evidence
returns an abstention without a model call. Malformed model output also returns
an abstention. The endpoint admits two concurrent requests per process, accepts
bodies up to 1 MiB, and caps the end-to-end budget at 8 seconds. Go can pass a
shorter budget with `X-Request-Timeout-Ms`. Capacity, timeout, and model connection
errors return a 503 with a machine-readable error code.

`src/huquqim_ml/contracts/generate.schema.json` holds `GenerateRequest`, `GenerateResponse` and the types they use, copied unchanged from the shared v2 wire definitions. `huquqim_ml.contracts.definition("generate", "GenerateRequest")` returns a schema for one definition. `huquqim_ml.generate.build_request` turns BM25 hits into a request whose passages carry the exact `source_text`, in rank order, at most eight. The cross-team fixture in `tests/fixtures/generate_example.json` is synthetic. 
### Citation check

`huquqim_ml.generate.verify_response(request, reply)` applies the same rules as the full-stack verifier to a model reply. Each citation must name a passage from the request and quote at least 10 characters of its text exactly, where only whitespace may differ. A claim with any failing citation is dropped. Any risk flag gives `professional_help`, while an abstention or no surviving claim gives `limited`. Text that is not JSON, breaks the `GenerateResponse` schema, or carries another `request_id` counts as an abstention. The result counts dropped claims by reason for offline evaluation.

Apostrophes are not unified. The official text writes oʻ and gʻ with U+02BB, so a quote typed with `'` is dropped even when it is otherwise correct. Such drops are counted as `apostrophe_mismatch`, separately from `quote_not_found`, so evaluation can measure them before anyone decides to change the shared contract on both sides.

### Ask a local model

`ask` runs the whole chain: BM25 picks up to eight provisions, `build_request` turns them into a `GenerateRequest`, the model replies under a JSON schema at temperature 0, and `verify_response` checks every quote. With no matching provisions it returns `limited` without calling the model.

```bash
# LM Studio serving Qwen3.5 9B on its default port
uv run python -m huquqim_ml.cli ask "$CORPUS" "Ish haqi qancha muddatda to'lanadi?"
```

Any OpenAI-compatible server works (`--base-url`, `--model`). The model cites passages by number, and the service maps the numbers to `provision_version_id` values. The service also sets `request_id` and `model_revision`, so the model never writes them. The prompt is versioned (`PROMPT_VERSION`, currently `generate-v2`). Qwen3.5 in LM Studio needs `reasoning_effort: "none"`, or the reply lands in `reasoning_content` and counts as invalid. This costs no reasoning, because with a JSON schema LM Studio constrains the thinking stream too: at `low` and `medium` the thinking held only the same JSON reply. Real thinking would mean dropping the enforced schema and checking the reply afterwards, which is an experiment for the evaluation run. LM Studio rejects `uniqueItems`, so the model schema leaves it out and the service removes repeated risk flags.

### Evaluation

Labeled cases are JSON Lines, one per line, valid against `src/huquqim_ml/contracts/eval_case.schema.json`. Each case gives the question, the provisions a complete answer must rest on (`required_provisions`), the right outcome (`answer`, `limited` or `professional_help`) and who reviewed the label (`reviewed_by`, null for a draft).

```bash
uv run python -m huquqim_ml.cli evaluate "$CORPUS" cases.jsonl "$OUT/eval" --retrieval-only  # no model call
uv run python -m huquqim_ml.cli evaluate "$CORPUS" cases.jsonl "$OUT/eval-qwen"             # with the model
```

The report directory is write-once. It holds `report.json` (summary, gates and lineage) and `cases.jsonl` (one result per case).

To score Analyze locally, add an optional `analysis.expected` object to a case. Label any of `journey`, `domain`, and `mentions`. Omitted fields are unscored. An explicit empty `mentions` list means any prediction counts as a false positive. Optional `analysis.history` and `analysis.facts` supply Analyze's context. The existing top-level `domain` still conditions generation. See `tests/fixtures/eval_analyze.jsonl` for four synthetic, unreviewed examples.

The report gives journey and domain accuracy, precision and recall for each journey, and micro-averaged mention precision and recall. A mention matches only when its field, value, start, and exclusive end all agree in the original question. Rates include their denominator and are null when it is zero. Per-case rows record predictions alongside the supplied labels for error analysis.

- **Retrieval:** `coverage@k` (k = 1, 3, 5, 8) is the share of answerable cases whose required provisions all appear in the top k. `no_hits_when_unanswerable` is the share of cases that should be refused where BM25 finds nothing, so the question stops before the model. Compare both when choosing an analyzer. On the 29-article wage corpus almost any off-topic question matches nothing, but across all of lex.uz most questions match some law, so this rate will fall close to zero there. Treat it as a diagnostic, not a safeguard: off-topic questions are stopped by the domain policy, the model's abstention and risk flags.
- **Generation:** outcome accuracy, answered when expected, false referral, risk recall, correct abstention, claims kept, drops by reason, invalid replies and latency percentiles.
- **Latency:** before the first case the run makes one untimed warm-up call and reports it as `warmup_seconds`. The client streams, so each case also records time to first token and prompt and reply token counts. Time to first token is mostly prompt reading, and the rest is reply writing.
- **Gates:** risk recall ≥ 0.98, correct abstention ≥ 0.90 and p95 latency ≤ 10 s. Risk recall uses every case labeled `professional_help` as its denominator. A model error on one of those cases counts as a missed referral and also appears in the error count. The unsupported-interpretation gate stays open until a lawyer audits the answers.
- **Lineage:** the Git commit and dirty state, corpus manifest hash, case file hash, top k, model and prompt version.
- **Draft labels:** a report with any unreviewed label carries a warning not to use it for promotion.

No reviewed cases exist yet.

#### Freeze a benchmark

Give each benchmark case a `benchmark` object with `family_id`, `split` (`dev` or
`test`), `input_locale`, and `journey`. The existing `locale` sets the answer
language. Use the same family ID for translations and paraphrases of the same
situation. The freeze and evaluation commands reject families that cross splits.

Use `evidence_groups` in place of `required_provisions` to label obligations that
can each be supported by more than one approved provision. For example,
`[["a", "b"], ["c"]]` requires either `a` or `b` and also `c`. A flat list of
required provisions treats each ID as a separate obligation.

```bash
uv run --locked python -m huquqim_ml.cli freeze-benchmark "$CORPUS" cases.jsonl "$OUT/benchmark"
uv run --locked python -m huquqim_ml.cli evaluate "$CORPUS" cases.jsonl "$OUT/dev-exact" \
  --benchmark "$OUT/benchmark" --split dev --retrieval-only --analyzer exact
```

Change the analyzer and output directory to compare rankings on the same
development cases. Run `--split test` after choosing the candidate. The manifest
pins the case file and prepared corpus by SHA-256. The report records the actual
analyzer and retrieval revision, the evaluator platform, and the serving hardware
if supplied with `--hardware`. It reports coverage by input locale, answer locale,
and journey, with an explicit zero count for empty slices. Model runs also
distinguish unsafe answers, unnecessary abstentions, and model errors.

`tests/fixtures/core_benchmark` is a seven-case synthetic regression fixture
pinned to the retained `core` snapshot. Use its `cases.jsonl` and pass that directory
to `--benchmark`. The answers and evidence labels still need legal review. Use a
reviewed set of natural questions to estimate retrieval quality.

Write questions as a person would ask them. The loader warns when a question
explicitly names an article number from its LexUZ evidence labels. It checks
common article references in Uzbek Latin, Uzbek Cyrillic, and Russian. Warnings
keep older case files loadable and identify rows to review before freezing.

#### Latency on the development Mac

Measured on 30 November 2026 with Qwen3.5 9B in LM Studio. The ten draft cases ran first with prompt v2 and with a trial prompt v3 interleaved, then once each at top-k 5 and 3. A random tag at the start of each question stopped LM Studio from reusing cached passages:

| top-k | time to first token p50 | total p50 | total p95 |
| --- | --- | --- | --- |
| 8 | 12.5 s | 18.9 s | 40.9 s |
| 5 | 9.3 s | 16.0 s | 25.6 s |
| 3 | 6.5 s | 13.2 s | 23.3 s |

The Mac reads about 440 prompt tokens per second and writes about 46. A passage costs about 690 tokens, so reading the prompt dominates. No top-k meets the 10-second gate on this machine, which makes that gate a question for the serving hardware. The trial prompt v3 capped claims and quote length; it did not shorten replies and was dropped.

LM Studio caches prompts it has already read. Rerunning the same cases therefore shows a very short time to first token, such as 0.7 s for 5,500 prompt tokens. Comparisons should use runs where the passages are not already cached.

### Running on a GPU server

The lab run uses the frozen `core` benchmark and the pinned text-only BF16
Qwen3.5 9B checkpoint. Start with an assigned Linux NVIDIA GPU with at least 24
GiB of available VRAM and a compatible driver. Confirm the GPU and available
memory before provisioning the model. [Qwen3.5 9B model card](https://huggingface.co/Qwen/Qwen3.5-9B)
and [vLLM GPU installation](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/).

| `--server` | Extra request fields |
| --- | --- |
| `lmstudio` (default) | `reasoning_effort: "none"` |
| `vllm` | `chat_template_kwargs: {"enable_thinking": false}` |
| `generic` | none |

1. Clone the repository and install the project in its own Python 3.12 environment.
   Record the exact revision of the clean `main` checkout for repeat runs.

   ```bash
   git clone https://github.com/cognivo-ai/arrakis.git
   cd arrakis
   uv sync --locked --python 3.12 --extra parquet --group dev
   mkdir -p data/core data/lab-runs
   git rev-parse HEAD > data/lab-runs/project-revision.txt
   ```

2. Copy the retained `core` archive to the lab using the transfer method the TA
   provides. The archive contains the four files from the prepared corpus root.
   Place `core-6a8afa34.tar.gz` in `data/`. Extract and verify it, then run the
   development split on CPU. Expect a report with four synthetic cases, including
   three answerable cases. Record how many return full evidence at rank five.
   The run directory names below must be new.

   ```bash
   tar -xzf data/core-6a8afa34.tar.gz -C data/core
   uv run --locked python -m huquqim_ml.cli verify data/core

   BENCH=tests/fixtures/core_benchmark
   uv run --locked python -m huquqim_ml.cli evaluate data/core "$BENCH/cases.jsonl" \
     data/lab-runs/dev-cpu --benchmark "$BENCH" --split dev --retrieval-only --analyzer exact
   ```

3. Install vLLM in a separate environment so the project keeps its locked
   dependencies. Record the GPU, driver, and installed vLLM version. The serving
   command binds to loopback and disables prefix caching for this measurement.
   The served model name includes the exact weights revision so the evaluator
   records it. [vLLM serving options](https://docs.vllm.ai/en/stable/cli/serve/).

   ```bash
   nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv \
     > data/lab-runs/gpu.csv
   uv venv --python 3.12 data/vllm-venv
   uv pip install --python data/vllm-venv/bin/python --torch-backend=auto 'vllm==0.34.0'
   data/vllm-venv/bin/vllm --version > data/lab-runs/vllm-version.txt

   MODEL=Qwen/Qwen3.5-9B
   MODEL_REV=c202236235762e1c871ad0ccb60c8ee5ba337b9a
   data/vllm-venv/bin/vllm serve "$MODEL" --revision "$MODEL_REV" \
     --tokenizer-revision "$MODEL_REV" --served-model-name "$MODEL@$MODEL_REV" \
     --host 127.0.0.1 --port 8000 --dtype bfloat16 --language-model-only \
     --max-model-len 16384 --max-num-seqs 2 --disable-prefix-caching --reasoning-parser qwen3
   ```

4. From another terminal in the repository root, check the model is serving and
   run one grounded question. Save the response. Look for `invalid: null` and
   inspect the outcome and kept citations before running the benchmark.

   ```bash
   MODEL=Qwen/Qwen3.5-9B
   MODEL_REV=c202236235762e1c871ad0ccb60c8ee5ba337b9a
   BASE_URL=http://127.0.0.1:8000/v1
   curl -fsS "$BASE_URL/models" > data/lab-runs/models.json
   uv run --locked python -m huquqim_ml.cli ask data/core \
     "Ish beruvchim maoshni vaqtida bermayapti. Ish haqini qachon to‘lashlari kerak?" \
     --server vllm --base-url "$BASE_URL" --model "$MODEL@$MODEL_REV" \
     --top-k 8 > data/lab-runs/ask.json
   ```

5. In the same terminal, run the frozen development split against vLLM. Replace
   the hardware description with the assigned GPU and VRAM from the lab.

   ```bash
   BENCH=tests/fixtures/core_benchmark
   GPU_DESCRIPTION='assigned GPU model and VRAM'
   uv run --locked python -m huquqim_ml.cli evaluate data/core "$BENCH/cases.jsonl" \
     data/lab-runs/dev-vllm --benchmark "$BENCH" --split dev --hardware "$GPU_DESCRIPTION" \
     --server vllm --base-url "$BASE_URL" --model "$MODEL@$MODEL_REV" --analyzer exact --top-k 8
   ```

Return `project-revision.txt`, `gpu.csv`, `vllm-version.txt`, `models.json`, `ask.json`, and the
`report.json` and `cases.jsonl` files from `dev-vllm`. Inspect the model revision,
input digests, invalid replies, error counts, first-token latency, and model-call
p95 in the report. The seven-case benchmark is synthetic and unreviewed. Use this
run to confirm the model path and collect diagnostic timing. Measure Go-to-service
latency and reviewed answer quality separately before applying launch gates.
