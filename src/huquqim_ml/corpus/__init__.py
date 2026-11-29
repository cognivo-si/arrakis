"""Reproducible legal corpora: capture a slice, build it, verify it.

A corpus directory holds:

- ``snapshot.json``    the captured rows and source evidence
- ``provisions.jsonl`` one row per article, valid against the ``Provision`` contract
- ``search.jsonl``     normalized search copies keyed by ``provision_version_id``
- ``manifest.json``    SHA-256 and row count for each file above
"""

from huquqim_ml.corpus.build import prepare_corpus
from huquqim_ml.corpus.capture import capture_snapshot
from huquqim_ml.corpus.model import WAGES, CorpusSlice, ProvisionRow, SearchRow, Snapshot
from huquqim_ml.corpus.verify import read_snapshot, verify_corpus

__all__ = [
    "WAGES",
    "CorpusSlice",
    "ProvisionRow",
    "SearchRow",
    "Snapshot",
    "capture_snapshot",
    "prepare_corpus",
    "read_snapshot",
    "verify_corpus",
]
