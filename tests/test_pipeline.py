"""Unit tests for the data-free parts of src/pipeline.py: filter, metrics,
hybrid extrapolation, cost model, metrics logging and the mock LLM client.

They need no data and no LLM:  python -m pytest -q
"""
import json

import numpy as np
import pandas as pd
import pytest

from src import pipeline, prompts


# --------------------------------------------------------------------------
# Filter: top-k% selection
# --------------------------------------------------------------------------
def test_select_candidates_keeps_the_top_fraction():
    scores = np.arange(100, dtype=float)          # 99 = most suspicious
    mask = pipeline.select_candidates(scores, 0.10)
    assert mask.sum() == 10
    assert mask[90:].all() and not mask[:90].any()


def test_select_candidates_includes_ties():
    # ties at the threshold are all kept: this is why 10% becomes 10.19% in the report
    scores = np.array([0, 0, 0, 1, 1, 1, 1, 1, 2, 3], dtype=float)
    mask = pipeline.select_candidates(scores, 0.30)
    assert mask.sum() == 7


def test_select_candidates_keeps_at_least_one_block():
    assert pipeline.select_candidates(np.array([0.1, 0.5, 0.2]), 0.0001).sum() == 1


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def test_prf_known_values():
    m = pipeline.prf([1, 1, 0, 0], [1, 0, 1, 0])
    assert m == pytest.approx({"precision": 0.5, "recall": 0.5, "f1": 0.5})


def test_prf_no_positive_prediction_gives_zero_not_error():
    assert pipeline.prf([1, 0], [0, 0])["precision"] == 0.0


def test_llm_quality_counts_invalid_as_normal():
    y = np.array([1, 1, 0])
    verdicts = pd.Series(["anomalous", "invalid", "normal"])
    m = pipeline.llm_quality(y, verdicts)
    assert m["recall"] == pytest.approx(0.5)
    assert m["invalid_rate"] == pytest.approx(1 / 3)


# --------------------------------------------------------------------------
# Hybrid estimate from a sample of candidates
# --------------------------------------------------------------------------
def test_extrapolate_perfect_llm_gives_the_filter_recall():
    y_test = np.array([1] * 10 + [0] * 90)
    cand = np.zeros(100, dtype=bool)
    cand[:8] = True     # filter keeps 8 of the 10 anomalies ...
    cand[10:20] = True  # ... and 10 normal blocks
    m = pipeline.extrapolate_hybrid(y_test, cand, np.array([1, 1, 0, 0]), np.array([1, 1, 0, 0]))
    assert m["precision"] == pytest.approx(1.0)
    assert m["recall"] == pytest.approx(0.8)    # cannot exceed the filter's recall


def test_extrapolate_matches_the_report_formula():
    # report 4.2: estimated hybrid recall = filter recall x LLM recall on candidates
    y_test = np.array([1] * 100 + [0] * 900)
    cand = np.zeros(1000, dtype=bool)
    cand[:90] = True                    # filter recall 0.9
    cand[100:200] = True
    sample_true = np.array([1] * 10 + [0] * 10)
    sample_pred = np.array([1] * 8 + [0] * 2 + [0] * 10)   # LLM recall 0.8, no false positive
    m = pipeline.extrapolate_hybrid(y_test, cand, sample_true, sample_pred)
    assert m["recall"] == pytest.approx(0.9 * 0.8)
    assert m["sample_fpr"] == 0.0


# --------------------------------------------------------------------------
# Cost model
# --------------------------------------------------------------------------
def test_cost_per_million_lines():
    c = pipeline.cost_per_million_lines(seconds_per_block=36.0, lines_per_block=10.0, usd_per_hour=0.5)
    assert c["blocks_per_million_lines"] == pytest.approx(100_000)
    assert c["hours"] == pytest.approx(1000.0)
    assert c["usd"] == pytest.approx(500.0)


# --------------------------------------------------------------------------
# metrics.csv logging
# --------------------------------------------------------------------------
def test_log_metric_replaces_instead_of_duplicating(tmp_path):
    path = tmp_path / "metrics.csv"
    pipeline.log_metric("exp", "f1", 0.5, path=path)
    pipeline.log_metric("exp", "precision", 0.7, path=path)
    pipeline.log_metric("exp", "f1", 0.9, path=path)
    df = pd.read_csv(path)
    assert len(df) == 2
    assert df.loc[df["metric"] == "f1", "value"].item() == pytest.approx(0.9)


# --------------------------------------------------------------------------
# Mock client + parser: the LLM step end to end without a model
# --------------------------------------------------------------------------
def test_mock_client_output_is_parsed():
    client = pipeline.make_client("mock", "unused")
    bad = prompts.build_messages(prompts._life() + ["writeBlock <*> received exception <*>"])
    good = prompts.build_messages(prompts._life())
    assert prompts.parse_response(client.chat(bad))["verdict"] == "anomalous"
    assert prompts.parse_response(client.chat(good))["verdict"] == "normal"
    assert json.loads(client.chat(good))["explanation"]
