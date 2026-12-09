# Vendored ML contracts

The source repository is `cognivo-ai/arrakis`. Each file below is copied byte-for-byte from the pinned Git object. Update the copies and this table together when adopting a new ML revision.

`make contracts-verify` compares the copies with their source blobs. It looks for a sibling `huquqim-ai` checkout by default and skips cleanly when that checkout is absent. Set `ML_REPO` to an absolute path for a different checkout. `make check` also verifies the release fixture hashes from `manifest.json` in every environment.

CI checks the raw-byte SHA-256 of every vendored file against this table and checks release payloads against the fixture manifest. The byte comparison against the ML source runs locally with `make contracts-verify` where the ML checkout exists.

| Vendored file | ML repository path | ML commit | sha256 |
| --- | --- | --- | --- |
| `contracts/analyze.schema.json` | `src/huquqim_ml/contracts/analyze.schema.json` | `965c1c94c12224f7b95abac1a9960a1ae6ed62d6` | `41552b1718563a33ca1eafe6e7a3e3f3a1ed12b6350405b9c31a728c54eb8050` |
| `contracts/eval_case.schema.json` | `src/huquqim_ml/contracts/eval_case.schema.json` | `965c1c94c12224f7b95abac1a9960a1ae6ed62d6` | `c05d7ffbb81be16b75aac2fcdd32ec66ba9737228a912d5ec0d3ef57dcfca513` |
| `contracts/generate.schema.json` | `src/huquqim_ml/contracts/generate.schema.json` | `965c1c94c12224f7b95abac1a9960a1ae6ed62d6` | `8cf8eccfe21412dc7559ccfb6257af2bb931f7de91a178a0de50a9508e9dab67` |
| `contracts/provision.schema.json` | `src/huquqim_ml/contracts/provision.schema.json` | `965c1c94c12224f7b95abac1a9960a1ae6ed62d6` | `12adc6ac442af33f67e22bb95d076044dcf65056767beea5e4fcfba29b92162a` |
| `contracts/release_manifest.schema.json` | `src/huquqim_ml/contracts/release_manifest.schema.json` | `965c1c94c12224f7b95abac1a9960a1ae6ed62d6` | `eb6191bbcabc98643898dd3cb0c95830149942a136ba67a5b95d9aebd0130613` |
| `contracts/fixtures/release/channels.jsonl` | `tests/fixtures/release/channels.jsonl` | `965c1c94c12224f7b95abac1a9960a1ae6ed62d6` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `contracts/fixtures/release/manifest.json` | `tests/fixtures/release/manifest.json` | `965c1c94c12224f7b95abac1a9960a1ae6ed62d6` | `1b03a54582aad82006493e5bf0a09e0cee400262581e52d583a8b8f8e78d7c70` |
| `contracts/fixtures/release/provisions.jsonl` | `tests/fixtures/release/provisions.jsonl` | `965c1c94c12224f7b95abac1a9960a1ae6ed62d6` | `746ffb1eac4e7f989457be54577c2f6c9bd0fa257c8d52b30989bdaa81270a9e` |
| `contracts/fixtures/release/related_corpus.jsonl` | `tests/fixtures/release/related_corpus.jsonl` | `965c1c94c12224f7b95abac1a9960a1ae6ed62d6` | `1bb346668b0877755290743719ba9be9e53752406adafe8ea2fca8dfe7a750da` |
| `contracts/fixtures/release/rules.jsonl` | `tests/fixtures/release/rules.jsonl` | `965c1c94c12224f7b95abac1a9960a1ae6ed62d6` | `1d070e64234f5f6efc18cfc03b4d90b537a5c0213cd69780e110d86a38f7588f` |
