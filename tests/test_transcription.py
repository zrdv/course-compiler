from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from course_compiler.transcription import (
    ChunkPlan,
    ResumeMismatchError,
    TranscriptionSettings,
    atomic_write_npy,
    atomic_write_json,
    audio_cache_path,
    build_document,
    format_timestamp,
    plan_chunks,
    segments_for_chunk,
    validate_resume,
)


def settings() -> TranscriptionSettings:
    return TranscriptionSettings(
        model="small",
        language="ru",
        device="cpu",
        compute_type="int8",
        cpu_threads=6,
        beam_size=5,
        temperature=0.0,
        internal_chunk_seconds=15,
        max_new_tokens=128,
        repetition_penalty=1.1,
        no_repeat_ngram_size=3,
        vad_filter=True,
        word_timestamps=False,
        chunk_seconds=10,
        overlap_seconds=1,
        range_start=0,
        range_end=25,
        initial_prompt="Go",
    )


class TimestampTests(unittest.TestCase):
    def test_formats_more_than_one_hour(self) -> None:
        self.assertEqual(format_timestamp(3_661.234), "01:01:01.234")


class ChunkPlanTests(unittest.TestCase):
    def test_plans_overlapping_context_without_overlapping_cores(self) -> None:
        chunks = plan_chunks(0, 25, 10, 1)
        self.assertEqual(len(chunks), 3)
        self.assertEqual(chunks[0], ChunkPlan(0, 0, 10, 0, 11))
        self.assertEqual(chunks[1], ChunkPlan(1, 10, 20, 9, 21))
        self.assertEqual(chunks[2], ChunkPlan(2, 20, 25, 19, 25))

    def test_rejects_excessive_overlap(self) -> None:
        with self.assertRaises(ValueError):
            plan_chunks(0, 10, 10, 5)


class SegmentTests(unittest.TestCase):
    def test_context_offset_and_midpoint_deduplication(self) -> None:
        plan = ChunkPlan(1, 10, 20, 9, 21)
        raw = [
            SimpleNamespace(
                start=0.0,
                end=1.0,
                text="previous",
                avg_logprob=-0.1,
                no_speech_prob=0.0,
                compression_ratio=1.0,
                temperature=0.0,
                words=None,
            ),
            SimpleNamespace(
                start=1.0,
                end=3.0,
                text="accepted",
                avg_logprob=-0.2,
                no_speech_prob=0.0,
                compression_ratio=1.1,
                temperature=0.0,
                words=None,
            ),
        ]
        accepted = segments_for_chunk(raw, plan, is_last=False)
        self.assertEqual([item["text"] for item in accepted], ["accepted"])
        self.assertEqual(accepted[0]["start"], 10.0)

    def test_discards_repetitive_silence_hallucination(self) -> None:
        plan = ChunkPlan(0, 0, 30, 0, 30)
        raw = [
            SimpleNamespace(
                start=0.0,
                end=30.0,
                text="GOMAXPROCS, " * 30,
                avg_logprob=-0.1,
                no_speech_prob=0.9,
                compression_ratio=10.0,
                temperature=0.0,
                words=None,
            )
        ]
        self.assertEqual(segments_for_chunk(raw, plan, is_last=True), [])


class PersistenceTests(unittest.TestCase):
    def test_atomic_json_is_valid(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "value.json"
            atomic_write_json(path, {"text": "срез"})
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"text": "срез"})
            self.assertEqual(list(path.parent.glob("*.tmp")), [])

    def test_audio_cache_is_stable_and_valid(self) -> None:
        import numpy as np

        source = {
            "path": "/video.mp4",
            "filename": "Урок 2.mp4",
            "size_bytes": 10,
            "mtime_ns": 20,
        }
        with tempfile.TemporaryDirectory() as directory:
            cache = audio_cache_path(Path(directory), source)
            self.assertEqual(cache, audio_cache_path(Path(directory), source))
            self.assertNotIn("Урок", cache.name)
            atomic_write_npy(cache, np.array([0.25, -0.5], dtype=np.float32))
            loaded = np.load(cache, allow_pickle=False)
            np.testing.assert_array_equal(loaded, [0.25, -0.5])

    def test_document_assigns_stable_ids(self) -> None:
        source = {"path": "/video.mp4", "filename": "video.mp4", "size_bytes": 1, "mtime_ns": 2}
        chunks = [
            {
                "index": 0,
                "status": "completed",
                "segments": [
                    {
                        "chunk_index": 0,
                        "start": 1.0,
                        "end": 2.0,
                        "text": "hello",
                    }
                ],
            }
        ]
        document = build_document(
            status="complete",
            source=source,
            settings=settings(),
            media_duration=25,
            chunks=chunks,
            created_at="2026-01-01T00:00:00+00:00",
            engine_version="test",
        )
        self.assertEqual(document["segments"][0]["id"], "seg-000001")
        self.assertEqual(document["segments"][0]["start_timestamp"], "00:00:01.000")

    def test_resume_rejects_changed_settings(self) -> None:
        source = {"path": "/video.mp4"}
        document = {
            "schema_version": 1,
            "source": source,
            "transcription": {**settings().__dict__, "model": "medium"},
        }
        with self.assertRaises(ResumeMismatchError):
            validate_resume(document, source, settings())


if __name__ == "__main__":
    unittest.main()
