from pathlib import Path

import pytest

from experiments.finetune_ict import legislation_rows, legislation_shards, shingles

_PROBE = (
    "Ish haqi har oyda kamida bir marta toʻlanadi va xodimga oʻz vaqtida beriladi. "
    "Ish beruvchi toʻlov kunini mehnat shartnomasida belgilashi shart."
)


def _row(seq: int, text: str, **fields: object) -> dict[str, object]:
    return {"seq": seq, "lex_uz_doc": -1, "lang": "uz_latn", "kind": "point", "status": "Y"} | {
        "text": text,
        **fields,
    }


def _sentences(topic: str) -> str:
    return (
        f"Ushbu qoida {topic} boʻyicha barcha tashkilotlarga birdek tatbiq etiladi. "
        f"Vazirlik {topic} masalasida yillik hisobotni belgilangan muddatda tayyorlaydi."
    )


def test_shingles_match_across_uzbek_scripts_and_apostrophes() -> None:
    latin = "Ish haqi har oyda kamida bir marta toʻlanadi va xodimga beriladi"
    cyrillic = "Иш ҳақи ҳар ойда камида бир марта тўланади ва ходимга берилади"
    assert shingles(latin) == shingles(cyrillic)
    assert shingles("juda qisqa matn") == set()


def test_legislation_rows_explain_every_dropped_row() -> None:
    rows = [
        _row(1, _sentences("soliq")),
        _row(2, _sentences("soliq").upper()),
        _row(3, _sentences("bojxona"), status="R"),
        _row(4, _sentences("transport"), kind="document"),
        _row(5, "Bitta gap bor xolos va boshqa hech narsa yoʻq."),
        _row(6, "Kirish qismi. " + _PROBE),
        _row(7, _sentences("taʼlim")),
        _row(8, None),
    ]

    kept, counts = legislation_rows(rows, [_PROBE], [_sentences("taʼlim")], 5, 0)

    assert [row["provision_version_id"] for row in kept] == ["hub:uz_latn:-1:1"]
    assert counts == {
        "rows": 8,
        "duplicate_text": 2,
        "not_in_force_or_not_provision": 2,
        "fewer_than_two_sentences": 2,
        "overlaps_probe_or_evidence": 1,
        "kept": 1,
    }


def test_legislation_rows_drop_cyrillic_copies_of_probe_articles() -> None:
    cyrillic = (
        "Иш ҳақи ҳар ойда камида бир марта тўланади ва ходимга ўз вақтида берилади. "
        "Иш берувчи тўлов кунини меҳнат шартномасида белгилаши шарт."
    )
    kept, counts = legislation_rows([_row(1, cyrillic, lang="uz_cyrl")], [_PROBE], [], 5, 0)
    assert kept == []
    assert counts["overlaps_probe_or_evidence"] == 1


def test_legislation_rows_keep_a_bounded_reproducible_sample() -> None:
    rows = [_row(seq, _sentences(f"mavzu{seq}")) for seq in range(50)]

    kept, counts = legislation_rows(rows, [], [], 7, 3)
    again, _ = legislation_rows(rows, [], [], 7, 3)

    assert counts["kept"] == 50
    assert len(kept) == 7
    assert kept == again
    assert len({row["provision_version_id"] for row in kept}) == 7
    assert any(int(row["provision_version_id"].rsplit(":", 1)[1]) >= 7 for row in kept)


def test_legislation_shards_select_requested_splits(tmp_path: Path) -> None:
    for name in ("uz_latn-00000-of-00002", "uz_latn-00001-of-00002", "ru-00000-of-00001"):
        (tmp_path / f"{name}.parquet").touch()
    assert [path.name for path in legislation_shards(tmp_path, ["uz_latn"])] == [
        "uz_latn-00000-of-00002.parquet",
        "uz_latn-00001-of-00002.parquet",
    ]
    with pytest.raises(FileNotFoundError, match="uz_cyrl"):
        legislation_shards(tmp_path, ["uz_cyrl"])
