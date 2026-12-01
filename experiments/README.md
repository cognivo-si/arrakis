# Retrieval vocabulary experiment

Run this experiment from the repository root with the prepared November 2026
`core` corpus and the frozen benchmark under `tests/fixtures/core_benchmark`.
The runner verifies both manifests before ranking the development partition.

| Variant | Ranking |
| --- | --- |
| `bm25` | Exact BM25 with the query's input locale |
| `synonym_bm25` | Exact BM25 with matching Uzbek synonym phrases appended |
| `dense` | Cosine similarity using a pinned embedding model, with each provision scored by its best chunk |
| `hybrid` | Reciprocal rank fusion of the first 20 exact BM25 and dense hits, with constant 60 |

For the lexical comparison, run:

```bash
corpus=../huquqim-ai-data/lexuz/core/sha256-6a8afa345528c5bbbc1ad9b002b317b633942c461c6b9a319ace694bf28b8e8b
uv run --locked python -m experiments.retrieval_vocabulary \
  "$corpus" tests/fixtures/core_benchmark
```

For the lab PC, follow [LAB.md](LAB.md) for the preflight, CUDA wheels, USB kit,
and run order. The default embedding model is multilingual E5-small, with about
471 MB in safetensors weights. Use `--dense-model` to select another pinned model
and set `--batch-size` and `--dtype` for its memory needs.
[Model files](https://huggingface.co/intfloat/multilingual-e5-small/tree/fd1525a9fd15316a2d503bf26ab031a61d056e98)

```bash
run_dir=$(mktemp -d "${TMPDIR:-/tmp}/huquqim-vocabulary.XXXXXXXX")
python -m experiments.retrieval_vocabulary "$corpus" tests/fixtures/core_benchmark \
  --dense-device cpu --dense-model intfloat/multilingual-e5-small > "$run_dir/dev.json"
printf '%s\n' "$run_dir/dev.json"
```

The report records source digests, development case IDs, each evidence group's
first rank through position 20, and whether the first five hits cover every
required group. For cases without evidence labels, coverage is `null`. A dense
run also records the model revision, formatting, device, dtype, batch size,
dependency versions, encoded chunks, and timings. It splits long search texts
into overlapping 384-token chunks and maps each chunk back to its provision ID.
Progress goes to stderr. Stdout contains the JSON report. Add `--save-vectors DIR`
to keep the encoded passages in a new directory: `passages.f32` holds
L2-normalized little-endian float32 rows, `chunks.jsonl` maps each row to its
provision ID, and `metadata.json` records the shape, model, formatting, and hashes
of the corpus and both files. Load the rows with
`numpy.fromfile(path, dtype="<f4").reshape(shape)`.
[Model usage](https://huggingface.co/intfloat/multilingual-e5-small#usage)

The synonym file is a draft with `reviewed_by: null`. On the synthetic
development fixture, it brought the wage article to rank 10 for both Uzbek
scripts. Neither lexical variant retrieved all required evidence in the top five
for any of the three answerable cases. Those cases cover two question families.
Keep the test split held back until selecting and freezing a candidate after
review. A quality claim needs a larger, independently labeled set.

## DigitalUz vocabulary audit

The DigitalUz audit samples short conversational Telegram posts in Uzbek Latin
and Cyrillic. It counts candidate phrases in those posts and the corresponding
terms in the verified LexUZ `core` index input. It also records Cyrillic tokens
that remain after transliteration. Every candidate in `digitaluz_terms.json`
requires review. The output contains aggregate counts and checksums.
[DigitalUz dataset card](https://huggingface.co/datasets/Digitaluz/uzbek-language-corpus)

From the repository root, set `corpus` as above and download the pinned shard
to a temporary directory. The audit reads only row group 0 and selects up to
2,000 qualifying posts per script in document-ID order.

```bash
audit_dir=$(mktemp -d "${TMPDIR:-/tmp}/huquqim-digitaluz.XXXXXXXX")
revision=69767c13e8b22eba7ac23ce1e99bb72a6e048cf0
shard=train-00030-of-00136.parquet
curl --fail --location \
  "https://huggingface.co/datasets/Digitaluz/uzbek-language-corpus/resolve/$revision/data/$shard" \
  --output "$audit_dir/$shard"
uv run --locked --extra parquet python -m experiments.digitaluz_audit \
  "$corpus" "$audit_dir/$shard" > "$audit_dir/audit.json"
```

The first audit selected 1,183 Latin and 2,000 Cyrillic posts. It found
`maoshi`, `maoshini`, and `maoshlar` in the sample. LexUZ search text used
`ish haqi` in 98 provisions. Adding the three observed forms to a separate
draft and passing it through `--synonyms` left all four development case
rankings unchanged. This comparison measures the draft on the existing
fixture. A separate, reviewed set of natural questions can assess whether
the added forms improve retrieval.
