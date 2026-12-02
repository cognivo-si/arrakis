"""Select LexUZ candidates for a caller-supplied journey."""

from collections.abc import Iterable

_JOURNEY_ACTS: dict[str, frozenset[str]] = {
    "wages": frozenset({"-6257288"}),
    "purchase": frozenset({"-4704"}),
}


def journey_provision_ids(
    journey: str | None, provision_ids: Iterable[str]
) -> frozenset[str] | None:
    """Return eligible IDs, or None for full-corpus retrieval.

    Both prepared and packaged indexes retain the LexUZ provision ID, whose act
    component is constant across article versions and languages.
    """
    acts = _JOURNEY_ACTS.get(journey) if journey is not None else None
    if acts is None:
        return None

    eligible = set()
    for provision in provision_ids:
        parts = provision.split(":", 2)
        if len(parts) == 3 and parts[0] == "lexuz" and parts[1] in acts:
            eligible.add(provision)
    if not eligible:
        raise ValueError(f"journey {journey!r} has no indexed provisions for acts {sorted(acts)}")
    return frozenset(eligible)
