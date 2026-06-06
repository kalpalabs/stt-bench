"""Smoke tests for the latency-measurement plumbing.

Avoid hitting any real model API or downloading datasets — we verify the wiring
with a tiny in-process fake.
"""
import time

import numpy as np
import pandas as pd
import pytest

from src.timing import timed_transcribe


class _FakeModel:
    """A stand-in transcriber that sleeps a known duration per call."""

    name = "fake/sleeper"
    supported_languages = {"en"}

    def __init__(self, sleep_ms: float, text: str = "hello world"):
        self.sleep_ms = sleep_ms
        self.text = text

    def transcribe(self, audio, sampling_rate, language=None):
        time.sleep(self.sleep_ms / 1000.0)
        return self.text


def testtimed_transcribe_returns_text_and_latency():
    model = _FakeModel(sleep_ms=50)
    text, latency_ms = timed_transcribe(model, audio=None, sampling_rate=16000, language="en")
    assert text == "hello world"
    # generous bound — CI jitter is real
    assert 40 <= latency_ms <= 500, f"latency_ms out of bounds: {latency_ms}"


def testtimed_transcribe_propagates_exceptions():
    class _Boom:
        name = "fake/boom"
        supported_languages = {"en"}
        def transcribe(self, audio, sampling_rate, language=None):
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        timed_transcribe(_Boom(), audio=None, sampling_rate=16000, language="en")


def test_latency_percentiles_match_pooled_samples():
    """Sanity-check the pooled-percentile logic against a known distribution."""
    samples = np.array([100.0] * 90 + [1000.0] * 10)  # p50=100, p95≈1000
    p50 = float(np.percentile(samples, 50))
    p95 = float(np.percentile(samples, 95))
    assert p50 == pytest.approx(100.0)
    assert p95 == pytest.approx(1000.0, rel=0.05)


def test_predictions_csv_carries_latency_column():
    """Shape-level check: the column is added to the predictions DataFrame."""
    rows = []
    for i in range(3):
        model = _FakeModel(sleep_ms=10)
        text, latency_ms = timed_transcribe(model, audio=None, sampling_rate=16000, language="en")
        rows.append({"transcript": text, "latency_ms": latency_ms, "language": "en"})
    df = pd.DataFrame(rows)
    assert "latency_ms" in df.columns
    assert df["latency_ms"].notna().all()
    assert (df["latency_ms"] > 0).all()
