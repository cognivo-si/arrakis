import json
from pathlib import Path

import pytest

from huquqim_ml.common.language import Language, Script, detect_input_language
from huquqim_ml.retrieval.transliteration import use_uzbek_transliteration

_DEVELOPMENT = json.loads(
    (Path(__file__).parents[1] / "fixtures" / "language_detection_dev.json").read_bytes()
)


# Uzbek Cyrillic and Russian demo wording is unreviewed.
@pytest.mark.parametrize(
    ("text", "language", "script"),
    [
        ("Oktabr oyligimning yarmini oldim.", "uz", "Latn"),
        ("Октябр ойлигимнинг ярмини олдим.", "uz", "Cyrl"),
        ("Мне выплатили только половину зарплаты за октябрь.", "ru", "Cyrl"),
        pytest.param("2026.", "und", "none", id="year-uz-latn"),
        pytest.param("2026.", "und", "none", id="year-uz-cyrl"),
        pytest.param("2026.", "und", "none", id="year-ru"),
        ("Qolganini ham hozir to‘lashdi.", "uz", "Latn"),
        ("Қолганини ҳам ҳозир тўлашди.", "uz", "Cyrl"),
        ("Остальное тоже уже выплатили.", "ru", "Cyrl"),
        ("Telefon oldim. Ikki kundan keyin ishlamay qoldi.", "uz", "Latn"),
        ("Телефон олдим. Икки кундан кейин ишламай қолди.", "uz", "Cyrl"),
        ("Я купил телефон, через два дня он перестал работать.", "ru", "Cyrl"),
        ("Do‘kondan.", "uz", "Latn"),
        ("Дўкондан.", "uz", "Cyrl"),
        ("В магазине.", "ru", "Cyrl"),
        ("Adashdim, uni bir tanishimdan oldim.", "uz", "Latn"),
        ("Адашдим, уни бир танишимдан олдим.", "uz", "Cyrl"),
        ("Ошибся, я купил его у знакомого.", "ru", "Cyrl"),
    ],
)
def test_detects_demo_input_language(text: str, language: Language, script: Script) -> None:
    assert detect_input_language(text) == {
        "language": language,
        "script": script,
        "uncertain": language == "und",
    }


@pytest.mark.parametrize(
    ("text", "language", "script"),
    [
        ("МАКТАБДАН КЕЛДИМ.", "uz", "Cyrl"),
        ("Ту\u0306лов", "uz", "Cyrl"),
        ("Мы купили телефон в магазине.", "ru", "Cyrl"),
        ("Telefon олдим.", "und", "mixed"),
        ("Қиш мы", "und", "Cyrl"),
        ("Телефон", "und", "Cyrl"),
        ("Hello", "und", "Latn"),
        ("", "und", "none"),
        ("🙂 42!", "und", "none"),
    ],
)
def test_distinguishes_language_from_script(text: str, language: Language, script: Script) -> None:
    assert detect_input_language(text) == {
        "language": language,
        "script": script,
        "uncertain": language == "und",
    }


@pytest.mark.parametrize(
    ("text", "script"),
    [
        ("Уч ойдан бери маош беришмаяпти", "Cyrl"),
        ("Директор маошни кечиктиряпти", "Cyrl"),
        ("Ish beruvchi maoshimni bermayapti", "Latn"),
    ],
)
def test_generalizes_to_reported_wage_queries(text: str, script: Script) -> None:
    assert detect_input_language(text) == {"language": "uz", "script": script, "uncertain": False}


@pytest.mark.parametrize(
    "text", ["Щётка", "Вызов", "Где эта запись?", "Начинает заметно тормозить."]
)
def test_generic_russian_cues_without_domain_vocabulary(text: str) -> None:
    assert detect_input_language(text) == {"language": "ru", "script": "Cyrl", "uncertain": False}
    assert not use_uzbek_transliteration(text)


@pytest.mark.parametrize(
    ("group", "text"),
    [
        pytest.param(group, text, id=f"{group}-{number:02}")
        for group, sentences in _DEVELOPMENT["cases"].items()
        for number, text in enumerate(sentences, 1)
    ],
)
def test_draft_development_search_routing(group: str, text: str) -> None:
    detected = detect_input_language(text)
    if group == "ru":
        assert detected["language"] != "uz"
        if not detected["uncertain"]:
            assert not use_uzbek_transliteration(text)
    elif group.startswith("uz_cyrl"):
        assert detected["script"] == "Cyrl"
        assert use_uzbek_transliteration(text)
    else:
        assert detected["script"] == "Latn"
        assert not use_uzbek_transliteration(text)
