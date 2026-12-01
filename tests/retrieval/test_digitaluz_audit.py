from experiments.digitaluz_audit import profile_terms, sample_posts


def test_audit_compares_sample_language_against_lexuz_vocabulary() -> None:
    posts = [
        {"id": "a", "text": "Maoshini oldi. Oyligim.", "script": "Latin"},
        {"id": "b", "text": "Маошини олди. Шаҳарда.", "script": "Cyrillic"},
        {"id": "c", "text": "nomaoshini", "script": "Latin"},
    ]
    profile = profile_terms(posts, ["Ish haqi to‘lanadi."], {"maoshini": "ish haqi"})
    assert profile["sample_documents"] == {"Latin": 2, "Cyrillic": 1}
    assert profile["terms"] == [
        {
            "phrase": "maoshini",
            "lexuz_term": "ish haqi",
            "digitaluz_documents": {"Latin": 1, "Cyrillic": 1},
            "lexuz_documents_with_term": 1,
        }
    ]
    assert profile["cyrillic_documents_with_residual_cyrillic"] == 0
    assert "Шаҳарда" not in str(profile)


def test_post_sample_uses_selected_source_register_and_both_scripts() -> None:
    base = {
        "source": "Telegram",
        "register": "Conversational",
        "script": "Latin",
        "text": "sample",
        "word_count": 1,
    }
    rows = [
        base | {"id": "2"},
        base | {"id": "0", "source": "Lex.uz"},
        base | {"id": "0", "register": "Official"},
        base | {"id": "0", "word_count": 251},
        base | {"id": "1"},
        base | {"id": "3", "script": "Cyrillic"},
        base | {"id": "0", "script": "Mixed"},
    ]
    assert [row["id"] for row in sample_posts(reversed(rows), 1)] == ["1", "3"]
