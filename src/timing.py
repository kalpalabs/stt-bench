"""Per-call latency measurement for transcribe() calls.

Kept dependency-free so the timing logic can be unit-tested without pulling in
torch/openai/deepgram at import time.
"""
import time
from typing import Any, Optional, Tuple


def timed_transcribe(
    model: Any,
    audio: Any,
    sampling_rate: int,
    language: Optional[str] = None,
) -> Tuple[Any, float]:
    """Call model.transcribe(...) and return (text, wall_clock_latency_ms).

    Latency is measured inside the worker thread so it reflects per-call API time,
    not queue wait time at the future level. Under concurrency > 1 the reported
    latency is per-call under that concurrency regime — see README for caveats.
    """
    t0 = time.perf_counter()
    text = model.transcribe(audio=audio, sampling_rate=sampling_rate, language=language)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return text, latency_ms
