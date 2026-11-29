from pathlib import Path

import pytest

from huquqim_ml.corpus import prepare_corpus, read_snapshot, verify_corpus
from tests.factories import snapshot


def test_rejects_a_tampered_file(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    prepare_corpus(snapshot(), corpus)
    provisions = corpus / "provisions.jsonl"
    provisions.write_bytes(provisions.read_bytes() + b"\n")

    with pytest.raises(ValueError, match="provisions.jsonl hash mismatch"):
        verify_corpus(corpus)
    with pytest.raises(ValueError, match="hash mismatch"):
        read_snapshot(corpus)
