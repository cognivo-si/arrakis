import pytest

from huquqim_ml.analyze.topics import classify


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Telefon ishlamayapti. Sotuvchiga yozsam bo‘ladimi?", ("purchase", "purchase")),
        ("Нуқсонли товарни қайтарсам бўладими?", ("purchase", "purchase")),
        ("Как написать продавцу?", ("purchase", "purchase")),
        ("Oyligimning bir qismi tushdi.", ("wages", "wages")),
        ("Иш ҳақимни беришмади.", ("wages", "wages")),
        ("Мне задержали заработную плату.", ("wages", "wages")),
        ("Uy egasi ertaga chiqib keting deyapti. Mumkinmi?", ("other", "housing")),
        ("Меня уволили вчера, сколько дней есть на обжалование в суде?", ("other", "employment")),
        ("Как узнать о пособии?", ("other", "benefits")),
        ("Aliment undirish uchun kimga murojaat qilaman?", ("other", "family")),
        ("Мактабга ҳужжат топшириш керакми?", ("other", "education")),
        ("MAʼMURIY JARIMANI qayerda tekshiraman?", ("other", "administrative")),
        ("Как зарегистрироваться предпринимателем?", ("other", "business")),
        ("Яшаш гувоҳномасини қандай оламан?", ("other", "migration")),
        ("Мне завели уголовное дело.", ("other", "criminal")),
        ("Ish haqida savol bor.", ("other", "other")),
        ("Qisman to‘landi.", ("other", "other")),
        ("Maoshim ham, aliment ham kechikyapti.", ("other", "other")),
        ("Maosh bo‘yicha jinoyat ishi ochilgan.", ("other", "criminal")),
    ],
)
def test_classify_current_question(question: str, expected: tuple[str, str]) -> None:
    assert classify(question, []) == expected


def test_history_only_supplies_domain_for_an_explicit_follow_up() -> None:
    history = [
        {"role": "user", "text": "Как узнать о пособии?"},
        {"role": "user", "text": "Когда выплатят зарплату?"},
        {"role": "assistant", "text": "Хотите спросить о школе?"},
    ]
    assert classify("Какие документы нужны?", history) == ("other", "wages")
    assert classify("Как оформить развод?", history) == ("other", "family")
    assert classify("Где припарковаться?", history) == ("other", "other")
    assert classify("Что делать дальше?", history[-1:]) == ("other", "other")
