"""Turn search tokens into index terms, with optional handling of Uzbek word endings.

Uzbek adds endings to a stem (haq, haqi, haqini, haqiga), so exact word forms
often miss a matching article. These analyzers are candidates for evaluation,
not linguistic stemmers:

- ``exact``: tokens as they are (the baseline).
- ``prefix5``: the first five characters of each token.
- ``suffix``: strips common Uzbek Latin noun endings (plural, second- and third-person
  possessive, case) up to three times, keeping a stem of at least three characters.

Each one is applied to documents and questions alike.
"""

from collections.abc import Callable

ANALYZERS = ("exact", "prefix5", "suffix")
DEFAULT_ANALYZER = "exact"

PREFIX_LENGTH = 5
MIN_STEM = 3
MAX_STRIPS = 3
# Plural, possessive and case endings, longest first so "lari" wins over "i".
# First-person "-im"/"-imiz" are left out: they cut real stems such as xodim (employee).
SUFFIXES = tuple(
    sorted(
        (
            "lar", "lari", "larni", "larga", "larda", "lardan", "larning",
            "ing", "ingiz", "i", "si",
            "ni", "ning", "ga", "ka", "qa", "da", "ta", "dan", "tan", "dagi", "gacha",
        ),
        key=lambda suffix: (-len(suffix), suffix),
    )
)  # fmt: skip


def exact(token: str) -> str:
    return token


def prefix5(token: str) -> str:
    return token[:PREFIX_LENGTH]


def strip_suffixes(token: str) -> str:
    """Remove up to three known endings while at least three characters remain."""
    for _ in range(MAX_STRIPS):
        for suffix in SUFFIXES:
            if token.endswith(suffix) and len(token) - len(suffix) >= MIN_STEM:
                token = token[: -len(suffix)]
                break
        else:
            break
    return token


def term_function(analyzer: str) -> Callable[[str], str]:
    """Return the function that maps one token to its index term."""
    functions = {"exact": exact, "prefix5": prefix5, "suffix": strip_suffixes}
    if analyzer not in functions:
        raise ValueError(f"unknown analyzer {analyzer!r}; choose one of {', '.join(ANALYZERS)}")
    return functions[analyzer]
