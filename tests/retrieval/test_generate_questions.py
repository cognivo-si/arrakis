import json
import socket
import sqlite3
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from experiments import generate_questions
from experiments.generate_questions import (
    CANDIDATES_FILE,
    GENERATION_FILE,
    LOCAL_FILTERS,
    Article,
    ChatClient,
    filter_questions,
    generate,
    parse_questions,
    roundtrip,
    sample_articles,
)
from experiments.retrieval_dense import CHUNK_OVERLAP, CHUNK_TOKENS, DENSE_MODELS
from huquqim_ml.common.io import json_line, json_lines, sha256_hex
from huquqim_ml.corpus.model import CORPUS_SCHEMA_VERSION
from huquqim_ml.evaluation.cases import load_cases

WAGE = Article(
    "lexuz:-6257288:uz_latn:0:253",
    "-6257288",
    "Ish haqi har oyda kamida bir marta to‘lanadi.",
)
OTHER = Article("lexuz:-111189:uz_latn:0:99", "-111189", "Taraflar yozma shartnoma tuzishadi.")
UZ = "Ish beruvchim maoshimni qachon berishi kerak?"
RU = "Когда мне должны выплатить мою зарплату?"
CYRL = "Иш берувчи маошимни қачон бериши керак?"


def _reply(*questions: str) -> str:
    return json.dumps({"questions": questions})


@pytest.mark.parametrize(
    "content",
    [
        "not JSON",
        '{"questions": ["a"]}',
        '{"questions": ["a", 3]}',
        '{"questions": ["a", "b", "c", "d"]}',
        '{"questions": ["a", "b"], "other": 1}',
        '{"questions": ["a", "b"], "questions": ["c", "d"]}',
        '{"questions": ["a", "b"]} trailing',
        r'{"questions": ["\ud800", "b"]}',
    ],
)
def test_strict_question_json(content: str) -> None:
    assert parse_questions(content) is None


def test_client_sends_schema_and_disables_thinking() -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        body = json.loads(request.content)
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        assert body["reasoning_effort"] == "none"
        assert body["response_format"]["type"] == "json_schema"
        assert body["seed"] == 37
        assert "Uzbek Cyrillic" in body["messages"][0]["content"]
        assert WAGE.text in body["messages"][1]["content"]
        return httpx.Response(200, json={"choices": [{"message": {"content": _reply(UZ, RU)}}]})

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        client = ChatClient(http, "http://127.0.0.1:8080")
        assert parse_questions(client.ask(WAGE, 37)) == [UZ, RU]


def test_client_rejects_reasoning_and_does_not_hide_transport_failure() -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"reasoning_content": "thought", "content": _reply(UZ, RU)}}
                ]
            },
        )

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        assert ChatClient(http, "http://127.0.0.1:8080/v1").ask(WAGE, 37) is None
    with httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(503))) as http:
        with pytest.raises(httpx.HTTPStatusError):
            ChatClient(http, "http://127.0.0.1:8080/v1").ask(WAGE, 37)


@pytest.mark.parametrize(
    ("question", "reason"),
    [
        ("253-modda bo‘yicha maoshimni qachon olaman?", "article_reference"),
        ("Модда 253 бўйича маошни қачон оламан?", "article_reference"),
        ("Где посмотреть статью № 253 о моей зарплате?", "article_reference"),
        ("Где мне прочитать 253-ю статью о моей зарплате?", "article_reference"),
        ("Qisqa?", "length"),
        ("A" * 301, "length"),
        ("Ish haqi har oyda kamida bir marta beriladimi?", "source_copy"),
        ("Иш ҳақи ҳар ойда камида бир марта бериладими?", "source_copy"),
        ("Can my employer help me with this?", "language"),
    ],
)
def test_local_filters(question: str, reason: str) -> None:
    seen: set[str] = set()
    counts: Counter[str] = Counter()
    rows = filter_questions(WAGE, [question], seen, counts)
    assert rows == []
    assert counts[reason] == 1


def test_local_candidates_are_deduplicated_and_have_no_rank() -> None:
    counts: Counter[str] = Counter()
    duplicate = "  ISH   BERUVCHIM maoshimni qachon berishi kerak !"
    rows = filter_questions(WAGE, [UZ, duplicate, RU, CYRL], set(), counts)
    assert [(row["locale"], row["script"]) for row in rows] == [
        ("uz_latn", "Latn"),
        ("ru", "Cyrl"),
        ("uz_cyrl", "Cyrl"),
    ]
    assert all("rank" not in row and row["reviewed_by"] is None for row in rows)
    assert all(row["provision_version_id"] == WAGE.id for row in rows)
    assert counts == {"duplicate": 1}


def test_excludes_evidence_aliases_and_samples_deterministically() -> None:
    case_path = Path("tests/fixtures/core_benchmark/cases.jsonl")
    cases, _ = load_cases(case_path)
    from experiments.finetune_ict import case_evidence_ids

    excluded = case_evidence_ids(cases)
    alias = Article("lexuz:-6257288:uz_cyrl:1:253", "-6257288", WAGE.text)
    more = [Article(f"lexuz:-47{i}:uz_latn:0:{i}", f"-47{i}", OTHER.text) for i in range(40)]
    rows = [WAGE, alias, *more]
    first, eligible = sample_articles(iter(rows), excluded, 9, 17)
    assert eligible == 40
    assert first == sample_articles(iter(reversed(rows)), excluded, 9, 17)[0]
    assert first != sample_articles(iter(rows), excluded, 9, 18)[0]
    assert len({row.id for row in first}) == 9


def test_weight_prioritizes_wages_and_consumer_acts() -> None:
    def rows(act: str) -> list[Article]:
        return [Article(f"lexuz:{act}:uz_latn:0:{i}", act, WAGE.text) for i in range(100)]

    articles = rows("-6257288") + rows("-4704") + rows("-111189")
    sample, _ = sample_articles(iter(articles), set(), 75, 13)
    counts = Counter(article.act for article in sample)
    assert counts["-6257288"] > counts["-111189"]
    assert counts["-4704"] > counts["-111189"]


def test_resume_preserves_completed_articles_and_refuses_overwrite(tmp_path: Path) -> None:
    output = tmp_path / "out"
    provenance = {"seed": 13, "corpus_manifest_sha256": "corpus"}
    articles = [WAGE, OTHER, Article("lexuz:-4704:uz_latn:0:1", "-4704", OTHER.text)]
    calls = []

    def ask(article: Article, seed: int) -> str:
        calls.append((article.id, seed))
        if article == OTHER and len(calls) == 2:
            raise OSError("interrupted")
        return _reply(UZ, RU) if article == WAGE else "invalid"

    with pytest.raises(OSError, match="interrupted"):
        generate(output, articles, provenance, ask)
    assert not (output / CANDIDATES_FILE).exists()
    with sqlite3.connect(output / "checkpoint.sqlite3") as db:
        assert db.execute("SELECT count(*) FROM completed").fetchone() == (1,)
    with pytest.raises(FileExistsError):
        generate(output, articles, provenance, ask)
    with pytest.raises(ValueError, match="configuration"):
        generate(output, articles, provenance | {"seed": 7}, ask, resume=True)

    report = generate(output, articles, provenance, ask, resume=True)
    assert calls == [(WAGE.id, 13), (OTHER.id, 14), (OTHER.id, 14), (articles[2].id, 15)]
    assert report["articles_completed"] == 3
    assert set(report["filter_counts"]) == set(LOCAL_FILTERS)
    assert report["filter_counts"]["parse_failure"] == report["candidates"] == 2
    lines = (output / CANDIDATES_FILE).read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["question"] for line in lines] == [UZ, RU]
    assert json.loads((output / GENERATION_FILE).read_bytes()) == report
    assert (
        generate(output, articles, provenance, ask, resume=True)["filter_counts"]
        == report["filter_counts"]
    )
    assert len(calls) == 4


def test_resume_rejects_an_unrelated_directory(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="checkpoint"):
        generate(tmp_path, [WAGE], {"seed": 13}, print, resume=True)


def test_resume_retains_duplicate_keys_from_earlier_articles(tmp_path: Path) -> None:
    output = tmp_path / "out"
    articles = [WAGE, OTHER]
    provenance = {"seed": 13}
    with pytest.raises(InterruptedError):

        def interrupt(article: Article, seed: int) -> str:
            if article == OTHER:
                raise InterruptedError
            return _reply(UZ, RU)

        generate(output, articles, provenance, interrupt)

    report = generate(
        output,
        articles,
        provenance,
        lambda article, seed: _reply(UZ, RU),
        resume=True,
    )
    assert report["filter_counts"]["duplicate"] == 2
    assert report["candidates"] == 2


def test_base_ranker_reuses_pinned_model_and_dense_chunking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    text = "a" * (CHUNK_TOKENS + 1)
    (tmp_path / "search.jsonl").write_text(
        json.dumps({"provision_version_id": WAGE.id, "search_text": text})
        + "\n"
        + json.dumps({"provision_version_id": OTHER.id, "search_text": "b"})
        + "\n",
        encoding="utf-8",
    )
    encoded: list[list[str]] = []

    class Vectors:
        def __init__(self) -> None:
            self.T = self

        def __matmul__(self, other: "Vectors") -> "Vectors":
            return self

        def float(self) -> "Vectors":
            return self

        def cpu(self) -> "Vectors":
            return self

        def tolist(self) -> list[list[int]]:
            return [[1, 9, 5]]

    class Model:
        max_seq_length: int

        def tokenizer(self, text: str, **kwargs: Any) -> dict[str, list[tuple[int, int]]]:
            assert kwargs == {
                "add_special_tokens": False,
                "truncation": False,
                "return_offsets_mapping": True,
            }
            return {"offset_mapping": [(pos, pos + 1) for pos in range(len(text))]}

        def encode(self, texts: list[str], **options: Any) -> Vectors:
            assert options["batch_size"] == 4
            assert options["prompt"] == "" and options["normalize_embeddings"]
            encoded.append(texts)
            return Vectors()

    def load(name: str, **options: Any) -> Model:
        assert name == "BAAI/bge-m3"
        assert options["revision"] == DENSE_MODELS[name].revision
        assert options["model_kwargs"] == {"use_safetensors": False, "torch_dtype": "test-f32"}
        return Model()

    modules = {
        "torch": SimpleNamespace(float32="test-f32"),
        "sentence_transformers": SimpleNamespace(SentenceTransformer=load),
    }
    monkeypatch.setattr(generate_questions, "import_module", modules.__getitem__)
    rank = generate_questions._base_ranker(tmp_path, "cpu", 4)
    assert rank([UZ]) == [[WAGE.id, OTHER.id]]
    assert encoded == [[text[:CHUNK_TOKENS], text[CHUNK_TOKENS - CHUNK_OVERLAP :], "b"], [UZ]]


def _core_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    corpus = tmp_path / "core"
    corpus.mkdir()
    articles = [
        WAGE,
        OTHER,
        Article("lexuz:-111189:uz_latn:0:100", OTHER.act, OTHER.text),
    ]
    files = {
        "provisions.jsonl": json_lines(
            {
                "provision_version_id": article.id,
                "official_act_id": article.act,
                "source_text": article.text
                + " Har bir taraf hujjatni vaqtida topshirishi kerak. "
                + "Sud bu kelishuv shartlariga binoan adolatli qaror qabul qiladi.",
            }
            for article in articles
        ),
        "search.jsonl": json_lines(
            {"provision_version_id": article.id, "search_text": article.text}
            for article in articles
        ),
    }
    for name, content in files.items():
        (corpus / name).write_bytes(content)
    manifest = json_line(
        {
            "slice": "core",
            "schema_version": CORPUS_SCHEMA_VERSION,
            "files": [
                {"path": name, "sha256": sha256_hex(content)} for name, content in files.items()
            ],
        }
    )
    (corpus / "manifest.json").write_bytes(manifest)
    monkeypatch.setattr(generate_questions, "CORE_MANIFEST_SHA256", sha256_hex(manifest))
    return corpus


def test_cli_separates_generation_from_ranking_and_records_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus = _core_fixture(tmp_path, monkeypatch)
    candidates = tmp_path / "raw"
    model_file = tmp_path / "test.gguf"
    model_file.write_bytes(b"fixture model bytes")
    model_sha = sha256_hex(model_file.read_bytes())
    monkeypatch.setattr(generate_questions, "MODEL_SHA256", model_sha)

    calls: list[str] = []

    def ask(client: ChatClient, article: Article, seed: int) -> str:
        calls.append(article.id)
        return _reply(UZ, RU, CYRL)

    monkeypatch.setattr(ChatClient, "ask", ask)
    monkeypatch.setattr(generate_questions, "_base_ranker", lambda *args: pytest.fail("loaded BGE"))
    monkeypatch.setattr(generate_questions, "_peak_rss_bytes", lambda: 1234)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_questions",
            "generate",
            str(corpus),
            str(candidates),
            "--endpoint",
            "http://127.0.0.1:8080/v1",
            "--model-file",
            str(model_file),
            "--seed",
            "13",
            "--articles",
            "1",
        ],
    )
    generate_questions.main()
    saved = json.loads((candidates / GENERATION_FILE).read_bytes())
    assert json.loads(capsys.readouterr().out) == saved
    assert len(calls) == 1 and WAGE.id not in calls
    source = calls[0]
    assert saved["candidates"] == 3
    assert saved["peak_rss_bytes"] == 1234
    assert not (candidates / "train-questions-gen.jsonl").exists()
    assert all(
        "rank" not in json.loads(line)
        for line in (candidates / CANDIDATES_FILE).read_bytes().splitlines()
    )

    def stopped(host: str, port: int) -> None:
        assert (host, port) == ("127.0.0.1", 8080)

    def load(corpus_path: Path, device: str, batch_size: int) -> generate_questions.Rank:
        assert corpus_path == corpus and device == "cuda" and batch_size == 3
        search_ids = [
            json.loads(line)["provision_version_id"]
            for line in (corpus_path / "search.jsonl").read_bytes().splitlines()
        ]
        assert len(search_ids) == 3 and WAGE.id in search_ids

        def rank(questions: list[str]) -> list[list[str]]:
            assert questions == [UZ, RU, CYRL]
            prefix = [WAGE.id] + [f"competitor-{number}" for number in range(18)]
            return [
                prefix + [source],
                prefix + [OTHER.id if source != OTHER.id else "other"] + [source],
                [source],
            ]

        return rank

    monkeypatch.setattr(ChatClient, "ask", lambda *args: pytest.fail("called LLM"))
    monkeypatch.setattr(generate_questions, "_require_server_stopped", stopped)
    monkeypatch.setattr(generate_questions, "_base_ranker", load)
    monkeypatch.setattr(generate_questions, "_peak_rss_bytes", lambda: 2345)
    output = tmp_path / "ranked"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_questions",
            "roundtrip",
            str(corpus),
            str(candidates),
            str(output),
            "--dense-device",
            "cuda",
            "--batch-size",
            "3",
            "--target-pairs",
            "1",
        ],
    )
    generate_questions.main()
    report = json.loads((output / "metadata.json").read_bytes())
    assert json.loads(capsys.readouterr().out) == report
    assert report["model"] == {
        "repo": "unsloth/Qwen3.5-9B-GGUF",
        "revision": "3885219b6810b007914f3a7950a8d1b469d598a5",
        "file": "Qwen3.5-9B-Q4_K_M.gguf",
        "sha256": model_sha,
    }
    assert report["llama_cpp_release"] == "b12919"
    assert report["prompt_sha256"] == sha256_hex(generate_questions.PROMPT.encode("utf-8"))
    assert report["sampling"]["article_limit"] == report["sampling"]["sampled_articles"] == 1
    assert report["sampling"]["eligible_articles"] == 2
    assert report["sampling"]["priority_act_weights"] == {"-6257288": 3, "-4704": 3}
    assert report["seed"] == 13
    assert report["excluded_cases"] == [
        {
            "file": path.name,
            "sha256": sha256_hex(path.read_bytes()),
            "cases": len(path.read_bytes().splitlines()),
        }
        for path in map(
            Path,
            (
                "tests/fixtures/core_benchmark/cases.jsonl",
                "experiments/questions/question-drafts-v1.jsonl",
            ),
        )
    ]
    assert report["peak_rss_bytes"] == {"generate": 1234, "roundtrip": 2345}
    assert report["filter_counts"] == dict.fromkeys(LOCAL_FILTERS, 0) | {
        "round_trip": 1,
        "pair_limit": 1,
        "kept": 1,
    }
    pairs = (output / "train-questions-gen.jsonl").read_bytes()
    assert sha256_hex(pairs) == report["pairs_sha256"]
    assert json.loads(pairs)["rank"] == 20
    assert report["kept_by_act"] == {source.split(":")[1]: 1}
    assert report["kept_rank_distribution"] == {"1": 0, "2-5": 0, "6-20": 1}
    assert json.loads(pairs)["question"] == UZ

    with pytest.raises(FileExistsError):
        roundtrip(corpus, candidates, output, device="cuda", batch_size=3, target=1)
    rerun = tmp_path / "rerun"
    roundtrip(corpus, candidates, rerun, device="cuda", batch_size=3, target=1)
    assert (rerun / "train-questions-gen.jsonl").read_bytes() == pairs

    (candidates / CANDIDATES_FILE).write_bytes(b"modified")
    monkeypatch.setattr(
        generate_questions, "_require_server_stopped", lambda *args: pytest.fail("server probed")
    )
    with pytest.raises(ValueError, match="differ from generation metadata"):
        roundtrip(corpus, candidates, tmp_path / "corrupt", device="cuda", batch_size=3, target=1)


def test_roundtrip_checks_for_a_stopped_server_without_an_http_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import nullcontext

    def connect(address: tuple[str, int], timeout: float) -> Any:
        assert address == ("127.0.0.1", 8080) and timeout == 2
        return nullcontext()

    monkeypatch.setattr(socket, "create_connection", connect)
    with pytest.raises(ValueError, match="stop llama-server"):
        generate_questions._require_server_stopped("127.0.0.1", 8080)

    def refused(address: tuple[str, int], timeout: float) -> Any:
        raise ConnectionRefusedError

    monkeypatch.setattr(socket, "create_connection", refused)
    generate_questions._require_server_stopped("127.0.0.1", 8080)


def test_optional_holdout_skips_the_same_articles_as_the_ict_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import argparse

    corpus = _core_fixture(tmp_path, monkeypatch)
    args = argparse.Namespace(
        corpus=corpus,
        exclude_cases=[],
        articles=10,
        seed=13,
        holdout_seed=None,
        holdout_fraction=None,
    )
    baseline, report = generate_questions._plan_generation(args)
    overlap = set(report["probe_holdout"]["sample_overlap_ids"])
    assert len(overlap) == 1
    args.holdout_seed = 13
    filtered, report = generate_questions._plan_generation(args)
    assert {article.id for article in filtered} == {article.id for article in baseline} - overlap
    assert report["probe_holdout"]["sample_overlap_ids"] == []


def test_roundtrip_metadata_groups_kept_pairs_by_act_and_rank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus = _core_fixture(tmp_path, monkeypatch)
    candidates = tmp_path / "raw"
    candidates.mkdir()
    source_rows = [(WAGE.id, 1), (OTHER.id, 2), (WAGE.id, 5), (OTHER.id, 6), (WAGE.id, 20)]
    source_rows.extend([(OTHER.id, 21), (OTHER.id, 1)])
    raw = json_lines(
        {"question": f"candidate-{index}", "provision_version_id": pid}
        for index, (pid, _) in enumerate(source_rows)
    )
    (candidates / CANDIDATES_FILE).write_bytes(raw)
    (candidates / GENERATION_FILE).write_bytes(
        json_line(
            {
                "corpus_manifest_sha256": sha256_hex((corpus / "manifest.json").read_bytes()),
                "candidates_sha256": sha256_hex(raw),
                "server": {"host": "127.0.0.1", "port": 8080},
                "filter_counts": dict.fromkeys(LOCAL_FILTERS, 0),
                "probe_holdout": {"sample_overlap_ids": []},
                "peak_rss_bytes": 1,
                "timings": {},
            }
        )
    )

    def rank(questions: list[str]) -> list[list[str]]:
        result = []
        for question in questions:
            pid, place = source_rows[int(question.removeprefix("candidate-"))]
            result.append([f"decoy-{index}" for index in range(place - 1)] + [pid])
        return result

    monkeypatch.setattr(generate_questions, "_require_server_stopped", lambda **kwargs: None)
    monkeypatch.setattr(generate_questions, "_base_ranker", lambda *args: rank)
    output = tmp_path / "ranked"
    roundtrip(corpus, candidates, output, device="cuda", batch_size=3, target=5)
    report = json.loads((output / "metadata.json").read_bytes())
    assert report["kept_by_act"] == {"-6257288": 3, "-111189": 2}
    assert report["kept_rank_distribution"] == {"1": 1, "2-5": 2, "6-20": 2}
    assert report["filter_counts"]["round_trip"] == 1
    assert report["filter_counts"]["pair_limit"] == 1
