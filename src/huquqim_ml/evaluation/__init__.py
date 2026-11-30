"""Offline evaluation: run labeled cases, score retrieval and answers, apply the gates."""

from huquqim_ml.evaluation.cases import EvalCase, load_cases
from huquqim_ml.evaluation.report import source_revision, summarize, write_report
from huquqim_ml.evaluation.run import CaseResult, EvaluationRun, evaluate

__all__ = [
    "CaseResult",
    "EvalCase",
    "EvaluationRun",
    "evaluate",
    "load_cases",
    "source_revision",
    "summarize",
    "write_report",
]
