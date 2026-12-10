from __future__ import annotations

import json
import hashlib
import math
import os
import re
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable

import numpy as np

SAMPLE_RATE = 16_000
SCHEMA_VERSION = 1


class ResumeMismatchError(RuntimeError):
    """Raised when a checkpoint belongs to different input or settings."""


@dataclass(frozen=True)
class ChunkPlan:
    index: int
    core_start: float
    core_end: float
    context_start: float
    context_end: float


@dataclass(frozen=True)
class TranscriptionSettings:
    model: str
    language: str
    device: str
    compute_type: str
    cpu_threads: int
    beam_size: int
    temperature: float
    internal_chunk_seconds: int
    max_new_tokens: int
    repetition_penalty: float
    no_repeat_ngram_size: int
    vad_filter: bool
    word_timestamps: bool
    chunk_seconds: float
    overlap_seconds: float
    range_start: float
    range_end: float
    initial_prompt: str


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def format_timestamp(seconds: float) -> str:
    milliseconds = max(0, round(seconds * 1000))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


def source_fingerprint(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    stat = resolved.stat()
    return {
        "path": str(resolved),
        "filename": resolved.name,
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def audio_cache_path(cache_dir: Path, source: dict[str, Any]) -> Path:
    identity = json.dumps(source, ensure_ascii=False, sort_keys=True).encode("utf-8")
    digest = hashlib.sha256(identity).hexdigest()[:12]
    stem = Path(str(source["filename"])).stem
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "-", stem).strip("-.") or "audio"
    return cache_dir / f"{safe_stem}-{digest}-{SAMPLE_RATE}hz.npy"


def atomic_write_npy(path: Path, audio: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as stream:
            np.save(stream, audio, allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def plan_chunks(
    start: float,
    end: float,
    chunk_seconds: float,
    overlap_seconds: float,
) -> list[ChunkPlan]:
    if start < 0:
        raise ValueError("start must be non-negative")
    if end <= start:
        raise ValueError("end must be greater than start")
    if chunk_seconds <= 0:
        raise ValueError("chunk_seconds must be positive")
    if overlap_seconds < 0:
        raise ValueError("overlap_seconds must be non-negative")
    if overlap_seconds * 2 >= chunk_seconds:
        raise ValueError("overlap_seconds must be less than half of chunk_seconds")

    count = math.ceil((end - start) / chunk_seconds)
    chunks: list[ChunkPlan] = []
    for index in range(count):
        core_start = start + index * chunk_seconds
        core_end = min(end, core_start + chunk_seconds)
        chunks.append(
            ChunkPlan(
                index=index,
                core_start=core_start,
                core_end=core_end,
                context_start=max(start, core_start - overlap_seconds),
                context_end=min(end, core_end + overlap_seconds),
            )
        )
    return chunks


def checkpoint_path(output_path: Path) -> Path:
    return output_path.with_suffix(".partial.json")


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def build_document(
    *,
    status: str,
    source: dict[str, Any],
    settings: TranscriptionSettings,
    media_duration: float,
    chunks: Iterable[dict[str, Any]],
    created_at: str,
    engine_version: str,
) -> dict[str, Any]:
    ordered_chunks = sorted(chunks, key=lambda item: item["index"])
    segments: list[dict[str, Any]] = []
    chunk_summaries: list[dict[str, Any]] = []

    for chunk in ordered_chunks:
        chunk_segments = chunk.get("segments", [])
        chunk_summaries.append(
            {
                key: value
                for key, value in chunk.items()
                if key != "segments"
            }
            | {"segments_count": len(chunk_segments)}
        )
        for segment in chunk_segments:
            segments.append(dict(segment))

    segments.sort(key=lambda item: (item["start"], item["end"]))
    for index, segment in enumerate(segments, start=1):
        segment["id"] = f"seg-{index:06d}"
        segment["start_timestamp"] = format_timestamp(segment["start"])
        segment["end_timestamp"] = format_timestamp(segment["end"])

    return {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "created_at": created_at,
        "updated_at": utc_now(),
        "source": source,
        "media": {
            "duration_seconds": round(media_duration, 3),
            "duration_timestamp": format_timestamp(media_duration),
            "sample_rate": SAMPLE_RATE,
        },
        "transcription": {
            "engine": "faster-whisper",
            "engine_version": engine_version,
            **asdict(settings),
        },
        "chunks": chunk_summaries,
        "segments": segments,
    }


def validate_resume(
    document: dict[str, Any],
    source: dict[str, Any],
    settings: TranscriptionSettings,
) -> None:
    if document.get("schema_version") != SCHEMA_VERSION:
        raise ResumeMismatchError("Checkpoint schema version does not match")
    if document.get("source") != source:
        raise ResumeMismatchError("Checkpoint belongs to a different or modified source file")

    existing = document.get("transcription", {})
    expected = asdict(settings)
    mismatches = [
        key for key, value in expected.items() if existing.get(key) != value
    ]
    if mismatches:
        joined = ", ".join(mismatches)
        raise ResumeMismatchError(f"Checkpoint settings differ: {joined}")


def completed_chunk_indices(document: dict[str, Any]) -> set[int]:
    return {
        int(chunk["index"])
        for chunk in document.get("chunks", [])
        if chunk.get("status") == "completed"
    }


def segments_for_chunk(
    raw_segments: Iterable[Any],
    plan: ChunkPlan,
    is_last: bool,
) -> list[dict[str, Any]]:
    accepted: list[dict[str, Any]] = []
    for segment in raw_segments:
        absolute_start = float(segment.start) + plan.context_start
        absolute_end = float(segment.end) + plan.context_start
        midpoint = (absolute_start + absolute_end) / 2
        in_core = midpoint >= plan.core_start and (
            midpoint < plan.core_end or (is_last and midpoint <= plan.core_end)
        )
        text = segment.text.strip()
        if not in_core or not text:
            continue

        # A long, highly repetitive segment emitted over probable silence is a
        # characteristic Whisper hallucination. Keep uncertain real speech,
        # but reject the conjunction of all three signals.
        if (
            float(segment.no_speech_prob) >= 0.8
            and float(segment.compression_ratio) >= 2.4
            and absolute_end - absolute_start >= 10
        ):
            continue

        item: dict[str, Any] = {
            "chunk_index": plan.index,
            "start": round(absolute_start, 3),
            "end": round(absolute_end, 3),
            "text": text,
            "avg_logprob": round(float(segment.avg_logprob), 6),
            "no_speech_prob": round(float(segment.no_speech_prob), 6),
            "compression_ratio": round(float(segment.compression_ratio), 6),
            "temperature": float(segment.temperature),
        }
        words = getattr(segment, "words", None)
        if words:
            item["words"] = [
                {
                    "start": round(float(word.start) + plan.context_start, 3),
                    "end": round(float(word.end) + plan.context_start, 3),
                    "word": word.word,
                    "probability": round(float(word.probability), 6),
                }
                for word in words
            ]
        accepted.append(item)
    return accepted
