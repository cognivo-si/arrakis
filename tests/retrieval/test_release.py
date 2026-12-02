import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from huquqim_ml.common.io import json_line, sha256_hex
from huquqim_ml.retrieval.release import build_indexes, load_index

FIXTURE = Path(__file__).parents[1] / "fixtures" / "release"
RELEASE = "fixture-2026-01"


def test_fresh_process_reloads_each_index(tmp_path: Path) -> None:
    def cli(*args: str | Path) -> dict[str, Any]:
        output = subprocess.check_output([sys.executable, "-m", "huquqim_ml.cli", *args])
        result: dict[str, Any] = json.loads(output)
        return result

    first, second = tmp_path / "first", tmp_path / "second"
    manifest = cli("build-index", FIXTURE, first)
    assert manifest["configuration"]["retrieval_revision"] == "release-bm25-v2-exact"
    assert cli("build-index", FIXTURE, second) == manifest
    assert cli("build-index", FIXTURE, first) == manifest
    for path in first.iterdir():
        assert path.read_bytes() == (second / path.name).read_bytes()
    digest = sha256_hex((first / "manifest.json").read_bytes())
    for scope, query, expected in [
        ("reviewed", "Fixture consumer act §1", ["fixture-P1-v1"]),
        ("reviewed", "ijarachi", []),
        ("related", "Fixture housing act §7", ["fixture-P3-v1"]),
        ("related", "unmatchedword", []),
    ]:
        result = cli("search-index", first, RELEASE, scope, query, "--manifest-sha256", digest)
        assert [hit["provision_version_id"] for hit in result["hits"]] == expected
        assert result["release_id"] == RELEASE
        assert result["retrieval_revision"] == "release-bm25-v2-exact-query-v4"


def test_rejects_corruption_and_wrong_release(tmp_path: Path) -> None:
    release = tmp_path / "release"
    shutil.copytree(FIXTURE, release)
    output = tmp_path / "output"
    build_indexes(release, output)
    with pytest.raises(ValueError, match="RELEASE_UNAVAILABLE"):
        load_index(output, "another-release", "reviewed")
    (output / "reviewed.jsonl").write_bytes(b"")
    with pytest.raises(ValueError, match="checksum"):
        load_index(output, RELEASE, "reviewed")
    (release / "rules.jsonl").write_bytes(b"")
    with pytest.raises(ValueError, match="checksum"):
        build_indexes(release, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_manifest_pin_rejects_consistent_but_different_index(tmp_path: Path) -> None:
    output = tmp_path / "index"
    build_indexes(FIXTURE, output)
    manifest_path = output / "manifest.json"
    digest = sha256_hex(manifest_path.read_bytes())
    assert load_index(output, RELEASE, "related", expected_manifest_sha256=digest).search(
        "Fixture housing act §7"
    )

    index_path = output / "related.jsonl"
    row = json.loads(index_path.read_bytes())
    row["terms"] = {"replacement": 1}
    index_path.write_bytes(json_line(row))
    manifest = json.loads(manifest_path.read_bytes())
    manifest["indexes"]["related"]["sha256"] = sha256_hex(index_path.read_bytes())
    manifest_path.write_bytes(json_line(manifest))

    # A matching release ID and internally consistent checksums do not identify the original.
    assert load_index(output, RELEASE, "related").search("replacement")
    with pytest.raises(ValueError, match="index manifest checksum mismatch"):
        load_index(output, RELEASE, "related", expected_manifest_sha256=digest)
    with pytest.raises(ValueError, match="expected index manifest SHA-256"):
        load_index(output, RELEASE, "related", expected_manifest_sha256="")


def test_optional_related_file_and_conflicting_rebuild(tmp_path: Path) -> None:
    release = tmp_path / "release"
    shutil.copytree(FIXTURE, release)
    manifest = json.loads((release / "manifest.json").read_bytes())
    output = tmp_path / "output"
    build_indexes(release, output)
    manifest["files"] = [f for f in manifest["files"] if f["path"] != "related_corpus.jsonl"]
    (release / "related_corpus.jsonl").unlink()
    (release / "manifest.json").write_bytes(json_line(manifest))
    with pytest.raises(FileExistsError):
        build_indexes(release, output)
    empty = tmp_path / "empty-related"
    build_indexes(release, empty)
    empty_index = load_index(empty, RELEASE, "related")
    for journey in (None, "mixed", "wages"):
        assert empty_index.search("fixture", 5, journey=journey) == []
    nonempty_index = load_index(output, RELEASE, "related")
    with pytest.raises(ValueError, match="wages.*-6257288"):
        nonempty_index.search("fixture", 5, journey="wages")


@pytest.mark.parametrize("change", ["reviewed", "text-hash", "duplicate-id", "row-count"])
def test_rejects_inconsistent_release(tmp_path: Path, change: str) -> None:
    release = tmp_path / "release"
    shutil.copytree(FIXTURE, release)
    path = release / "related_corpus.jsonl"
    row = json.loads(path.read_bytes())
    if change == "reviewed":
        row["reviewed"] = True
    elif change == "text-hash":
        row["source_text"] += " changed"
    elif change == "duplicate-id":
        row["provision_version_id"] = "fixture-P1-v1"
    path.write_bytes(json_line(row))
    manifest = json.loads((release / "manifest.json").read_bytes())
    entry = next(f for f in manifest["files"] if f["path"] == path.name)
    entry["sha256"] = sha256_hex(path.read_bytes())
    if change == "row-count":
        entry["rows"] += 1
    (release / "manifest.json").write_bytes(json_line(manifest))
    with pytest.raises(ValueError):
        build_indexes(release, tmp_path / "index")


def test_packaged_rankings_on_competing_provisions(tmp_path: Path) -> None:
    release = tmp_path / "release"
    shutil.copytree(FIXTURE, release)
    path = release / "related_corpus.jsonl"
    template = json.loads(path.read_bytes())
    rows = []
    for pid, title, body, language in [
        ("b", "Mehnat kodeksi", "Toʻlov sanasi", "uz_latn"),
        ("a", "Mehnat kodeksi", "Toʻlov sanasi", "uz_latn"),
        ("c", "Oila kodeksi", "Nikoh yoshi", "uz_latn"),
        ("d", "Меҳнат кодекси", "Тўлов санаси", "uz_cyrl"),
        ("e", "Ish haqi", "Oktabr oyligimning yarmini oldim.", "uz_latn"),
    ]:
        rows.append(
            json_line(
                template
                | {
                    "provision_version_id": pid,
                    "official_act_id": title,
                    "act_title": title,
                    "article_locator": "17-modda" if language == "uz_latn" else "17-модда",
                    "source_language": language,
                    "source_text": body,
                    "source_text_sha256": sha256_hex(body.encode()),
                }
            )
        )
    path.write_bytes(b"".join(rows))
    manifest = json.loads((release / "manifest.json").read_bytes())
    entry = next(f for f in manifest["files"] if f["path"] == path.name)
    entry.update(rows=len(rows), sha256=sha256_hex(path.read_bytes()))
    (release / "manifest.json").write_bytes(json_line(manifest))
    output = tmp_path / "output"
    build_indexes(release, output)
    index = load_index(output, RELEASE, "related")
    assert index.revision == "release-bm25-v2-exact-query-v4"
    assert index.search("Oila kodeksi 17-modda", 1)[0].provision_version_id == "c"
    assert index.search("Октябр ойлигимнинг ярмини олдим.", 1)[0].provision_version_id == "e"
    for spelling in ("to'lov", "to‘lov"):
        assert [hit.provision_version_id for hit in index.search(spelling, 5)] == ["a", "b", "d"]
    assert index.search("тўлов", 5) == index.search("to‘lov", 5)
    assert index.search("to‘lov", 5)[-1].article_locator == "17-модда"
    for limit in (0, 21):
        with pytest.raises(ValueError, match="top_k"):
            index.search("17-modda", limit)


def test_old_packaged_index_keeps_original_index_tokens(tmp_path: Path) -> None:
    content = json_line({"id": "legacy", "locator": "17-модда", "terms": {"тўлов": 1}})
    (tmp_path / "related.jsonl").write_bytes(content)
    (tmp_path / "manifest.json").write_bytes(
        json_line(
            {
                "release_id": RELEASE,
                "configuration": {
                    "retrieval_revision": "release-bm25-v1-exact",
                    "analyzer": "exact",
                    "k1": 1.2,
                    "b": 0.75,
                },
                "indexes": {"related": {"rows": 1, "sha256": sha256_hex(content)}},
            }
        )
    )

    index = load_index(tmp_path, RELEASE, "related")
    assert index.revision == "release-bm25-v1-exact"
    assert index.search("тўлов")[0].provision_version_id == "legacy"
    assert index.search("to‘lov") == []
