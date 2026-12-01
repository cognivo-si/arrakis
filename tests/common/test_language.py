import pytest

from huquqim_ml.common.language import Language, Script, detect_input_language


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
