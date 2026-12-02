import json
import os
import struct
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from experiments.retrieval_dense import (
    dense_rankings,
    passage_chunks,
    rank_passages,
    reciprocal_rank_fusion,
)
from experiments.retrieval_vocabulary import expand_query, main, run_experiment
from huquqim_ml.common.io import json_lines, sha256_hex
from huquqim_ml.corpus import prepare_corpus
from huquqim_ml.evaluation.benchmark import freeze_benchmark
from tests.evaluation.test_benchmark import WAGE, row
from tests.factories import article, snapshot

SYNONYMS = Path(__file__).resolve().parents[2] / "experiments" / "retrieval_synonyms.json"


def test_expansion_matches_complete_words_in_both_uzbek_scripts() -> None:
    rules = {"maoshimni": "ish haqi", "o'zgardi": "o'zgarish"}
    assert expand_query("MAOSHIMNI o‘zgardi", "uz_latn", rules) == ["ish haqi", "o'zgarish"]
    assert expand_query("Маошимни қачон беришади?", "uz_cyrl", rules) == ["ish haqi"]
    assert expand_query("nomaoshimni", "uz_latn", rules) == []
    assert expand_query("Маошимни", "ru", rules) == []


def test_experiment_scores_only_development_questions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus = tmp_path / "corpus"
    prepare_corpus(
        snapshot(article(10, "153", text="Ish haqi miqdori haqida faqat sinov uchun matn." * 2)),
        corpus,
    )
    cases = tmp_path / "cases.jsonl"
    dev = row("development", "dev", [[WAGE]]) | {"question": "Maoshimni?"}
    cases.write_bytes(json_lines([dev, row("held-out", "test", [[WAGE]])]))
    benchmark = tmp_path / "benchmark"
    freeze_benchmark(corpus, cases, benchmark)

    def dense_rank(
        corpus_path: Path, questions: list[str], device: str, depth: int, **options: Any
    ) -> tuple[list[list[str]], dict[str, Any]]:
        assert corpus_path == corpus
        assert questions == ["Maoshimni?"]
        assert device == "cpu" and depth == 20
        assert options == {
            "model_name": "intfloat/multilingual-e5-small",
            "batch_size": 32,
            "dtype": "float32",
            "vectors_dir": None,
        }
        return [[WAGE]], {"model": "synthetic"}

    monkeypatch.setattr("experiments.retrieval_vocabulary.dense_rankings", dense_rank)
    report = run_experiment(corpus, cases, benchmark, SYNONYMS, dense_device="cpu")

    assert report["split"] == "dev"
    assert report["synonyms_reviewed_by"] is None
    (result,) = report["cases"]
    assert result["id"] == "development"
    assert result["rankings"]["bm25"]["covered_at_5"] is False
    assert result["rankings"]["synonym_bm25"]["covered_at_5"] is True
    assert result["rankings"]["hybrid"]["retrieved"] == [WAGE]
    assert report["dense"]["model"] == "synthetic"


def test_dense_ranking_and_fusion_use_unique_provision_ids() -> None:
    ranked = rank_passages(["a", "b", "a", "c"], [0.2, 0.5, 0.8, 0.5], 3)
    assert ranked == ["a", "b", "c"]
    assert reciprocal_rank_fusion(["outside", "b", "a"], ranked) == ["a", "b", "outside", "c"]


def test_passage_chunks_cover_the_tail_with_overlap() -> None:
    text = "а" * 320 + "б" * 64 + "в" * 10
    offsets = [(position, position + 1) for position in range(len(text))]
    assert passage_chunks(text, offsets) == [text[:384], text[320:]]
    assert passage_chunks(text[:384], offsets[:384]) == [text[:384]]


_INSTRUCTION = (
    "Instruct: Given a web search query, retrieve relevant passages that answer the query"
)


class FakeEmbeddings:
    def __init__(self, size: int) -> None:
        self.size = size
        self.shape = (size, 2)
        self.T = self

    def astype(self, dtype: str, order: str) -> "FakeEmbeddings":
        assert dtype == "<f4" and order == "C"
        return self

    def tobytes(self) -> bytes:
        values = [value for row in range(self.size) for value in (float(row), 0.5)]
        return struct.pack(f"<{len(values)}f", *values)

    def __matmul__(self, other: "FakeEmbeddings") -> SimpleNamespace:
        return SimpleNamespace(tolist=lambda: [[1.0] * other.size for _ in range(self.size)])


class FakeEncoder:
    def __init__(self, prompt: str | None) -> None:
        self.prompts = {} if prompt is None else {"query": prompt}
        self.max_seq_length = 0
        self.calls: list[tuple[list[str], dict[str, Any]]] = []

    def tokenizer(self, text: str, **kwargs: Any) -> dict[str, list[tuple[int, int]]]:
        assert kwargs["return_offsets_mapping"] and not kwargs["truncation"]
        return {"offset_mapping": [(i, i + 1) for i in range(len(text))]}

    def encode(self, texts: list[str], **options: Any) -> FakeEmbeddings:
        print("fake encoder output")
        prefix = self.prompts[options["prompt_name"]] if "prompt_name" in options else ""
        self.calls.append(([prefix + text for text in texts], options))
        return FakeEmbeddings(len(texts))


def _fake_embedding_stack(
    monkeypatch: pytest.MonkeyPatch, encoder: FakeEncoder
) -> list[tuple[str, dict[str, Any]]]:
    loads: list[tuple[str, dict[str, Any]]] = []

    def load(model: str, **options: Any) -> FakeEncoder:
        loads.append((model, options))
        return encoder

    modules = {
        "sentence_transformers": SimpleNamespace(SentenceTransformer=load),
        "torch": SimpleNamespace(
            __version__="fake-torch",
            version=SimpleNamespace(cuda="12.8"),
            cuda=SimpleNamespace(get_device_name=lambda device: "RTX fixture"),
            bfloat16="fake-bfloat16",
            float32="fake-float32",
        ),
    }
    monkeypatch.setattr("experiments.retrieval_dense.import_module", modules.__getitem__)
    monkeypatch.setattr("experiments.retrieval_dense.metadata.version", lambda name: "test-version")
    return loads


@pytest.mark.parametrize(
    ("model", "revision", "limit", "query_prefix", "passage_prefix", "named_prompt"),
    [
        (
            "intfloat/multilingual-e5-small",
            "fd1525a9fd15316a2d503bf26ab031a61d056e98",
            512,
            "query: ",
            "passage: ",
            False,
        ),
        (
            "intfloat/multilingual-e5-large-instruct",
            "274baa43b0e13e37fafa6428dbc7938e62e5c439",
            512,
            _INSTRUCTION + "\nQuery: ",
            "",
            False,
        ),
        ("BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181", 8192, "", "", False),
        (
            "Snowflake/snowflake-arctic-embed-l-v2.0",
            "ac6544c8a46e00af67e330e85a9028c66b8cfd9a",
            8192,
            "query: ",
            "",
            True,
        ),
        (
            "Qwen/Qwen3-Embedding-0.6B",
            "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
            32768,
            _INSTRUCTION + "\nQuery:",
            "",
            True,
        ),
        (
            "Qwen/Qwen3-Embedding-4B",
            "5cf2132abc99cad020ac570b19d031efec650f2b",
            32768,
            _INSTRUCTION + "\nQuery:",
            "",
            True,
        ),
    ],
)
def test_dense_models_keep_pinned_format_and_load_options(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    revision: str,
    limit: int,
    query_prefix: str,
    passage_prefix: str,
    named_prompt: bool,
) -> None:
    passage = "Sinov matni"
    question = "Ish haqi?"
    (tmp_path / "search.jsonl").write_bytes(
        json_lines([{"provision_version_id": WAGE, "search_text": passage}])
    )
    encoder = FakeEncoder(query_prefix if named_prompt else None)
    loads = _fake_embedding_stack(monkeypatch, encoder)

    rankings, report = dense_rankings(
        tmp_path, [question], "cuda", 20, model_name=model, batch_size=1, dtype="bfloat16"
    )

    assert rankings == [[WAGE]]
    assert loads == [
        (
            model,
            {
                "revision": revision,
                "device": "cuda",
                "trust_remote_code": False,
                "model_kwargs": {
                    "use_safetensors": model != "BAAI/bge-m3",
                    "torch_dtype": "fake-bfloat16",
                },
            },
        )
    ]
    assert encoder.max_seq_length == limit
    (passages, passage_options), (queries, query_options) = encoder.calls
    assert passages == [passage_prefix + passage] and queries == [query_prefix + question]
    assert query_options.get("prompt_name") == ("query" if named_prompt else None)
    for options in (passage_options, query_options):
        assert options["show_progress_bar"] is True and options["batch_size"] == 1
    assert report["revision"] == revision and report["max_sequence_length"] == limit
    assert report["weights"] == ("pytorch_model.bin" if model == "BAAI/bge-m3" else "safetensors")
    assert report["formatting"] == {
        "query_prefix": query_prefix,
        "passage_prefix": passage_prefix,
        "query_prompt_name": "query" if named_prompt else None,
    }
    assert report["dtype"] == "bfloat16" and report["batch_size"] == 1
    assert report["device"] == "cuda" and report["gpu_name"] == "RTX fixture"
    assert report["torch_version"] == "fake-torch" and report["cuda_version"] == "12.8"
    assert report["vectors"] is None


def test_dense_rankings_save_passage_vectors_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    long_text = "a" * 400
    search = json_lines(
        [
            {"provision_version_id": "long", "search_text": long_text},
            {"provision_version_id": "short", "search_text": "Sinov"},
        ]
    )
    (corpus / "search.jsonl").write_bytes(search)
    (corpus / "manifest.json").write_bytes(b'{"fixture": true}\n')
    loads = _fake_embedding_stack(monkeypatch, FakeEncoder(None))
    output = tmp_path / "vectors"

    _, report = dense_rankings(corpus, ["Savol"], "cpu", 20, vectors_dir=output)

    assert sorted(path.name for path in output.iterdir()) == [
        "chunks.jsonl",
        "metadata.json",
        "passages.f32",
    ]
    vector_bytes = (output / "passages.f32").read_bytes()
    assert struct.unpack("<6f", vector_bytes) == (0.0, 0.5, 1.0, 0.5, 2.0, 0.5)
    chunks = [json.loads(line) for line in (output / "chunks.jsonl").read_bytes().splitlines()]
    assert chunks == [
        {"row": 0, "provision_version_id": "long", "chunk": 0},
        {"row": 1, "provision_version_id": "long", "chunk": 1},
        {"row": 2, "provision_version_id": "short", "chunk": 0},
    ]
    metadata = json.loads((output / "metadata.json").read_bytes())
    assert metadata["model"] == "intfloat/multilingual-e5-small"
    assert metadata["revision"] == "fd1525a9fd15316a2d503bf26ab031a61d056e98"
    assert metadata["formatting"]["passage_prefix"] == "passage: "
    assert metadata["model_dtype"] == "float32" and metadata["shape"] == [3, 2]
    assert metadata["corpus_manifest_sha256"] == sha256_hex(b'{"fixture": true}\n')
    assert metadata["search_sha256"] == sha256_hex(search)
    assert metadata["files"]["passages.f32"] == sha256_hex(vector_bytes)
    assert report["vectors"] == {
        "layout": "float32 little-endian, row-major, L2-normalized",
        "shape": [3, 2],
        "files": metadata["files"],
    }
    assert str(output) not in json.dumps(report)

    with pytest.raises(FileExistsError, match="vector output already exists"):
        dense_rankings(corpus, ["Savol"], "cpu", 20, vectors_dir=output)
    assert len(loads) == 1


def test_dense_rankings_check_vector_parent_before_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loads = _fake_embedding_stack(monkeypatch, FakeEncoder(None))

    with pytest.raises(FileNotFoundError, match="vector output parent is missing"):
        dense_rankings(tmp_path, ["Savol"], "cpu", 20, vectors_dir=tmp_path / "a" / "b")
    assert loads == []


def test_dense_cli_keeps_json_on_stdout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus = tmp_path / "corpus"
    prepare_corpus(snapshot(), corpus)
    cases = tmp_path / "cases.jsonl"
    cases.write_bytes(
        json_lines([row("development", "dev", [[WAGE]]), row("test", "test", [[WAGE]])])
    )
    benchmark = tmp_path / "benchmark"
    freeze_benchmark(corpus, cases, benchmark)
    (benchmark / "cases.jsonl").write_bytes(cases.read_bytes())
    _fake_embedding_stack(monkeypatch, FakeEncoder(None))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "retrieval_vocabulary",
            str(corpus),
            str(benchmark),
            "--dense-device",
            "cpu",
            "--batch-size",
            "1",
        ],
    )

    main()

    out, err = capsys.readouterr()
    report = json.loads(out)
    assert report["dense"]["model"] == "intfloat/multilingual-e5-small"
    assert report["dense"]["chunks"] >= 1
    assert report["dense"]["timings"]["total_seconds"] >= 0
    assert "loading intfloat/multilingual-e5-small on cpu" in err
    assert "articles ->" in err and "chunks" in err
    assert "encoding passages" in err and "encoding queries" in err and "done in " in err
    assert "fake encoder output" in err


def test_cli_rejects_unknown_dense_model(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["retrieval_vocabulary", "corpus", "benchmark", "--dense-model", "unknown/model"],
    )
    with pytest.raises(SystemExit, match="2"):
        main()
    assert "invalid choice" in capsys.readouterr().err


def test_cli_requires_a_dense_device_to_save_vectors(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["retrieval_vocabulary", "corpus", "benchmark", "--save-vectors", "vectors"],
    )
    with pytest.raises(SystemExit, match="2"):
        main()
    assert "--save-vectors requires --dense-device" in capsys.readouterr().err


def test_dense_import_disables_hub_safetensors_conversion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib

    from experiments import retrieval_dense

    monkeypatch.delenv("DISABLE_SAFETENSORS_CONVERSION", raising=False)
    importlib.reload(retrieval_dense)
    assert os.environ["DISABLE_SAFETENSORS_CONVERSION"] == "true"

    monkeypatch.setenv("DISABLE_SAFETENSORS_CONVERSION", "false")
    importlib.reload(retrieval_dense)
    assert os.environ["DISABLE_SAFETENSORS_CONVERSION"] == "false"
