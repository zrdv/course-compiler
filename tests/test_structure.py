from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from course_compiler.structure import (
    StructureError,
    assemble_workspace,
    next_unit,
    prepare_workspace,
    result_schema,
    validate_unit_result,
    validate_workspace,
    workspace_status,
)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def transcript_payload() -> dict:
    return {
        "schema_version": 1,
        "status": "complete",
        "source": {"filename": "lesson.mp4"},
        "segments": [
            {"id": "seg-000001", "start": 0.0, "end": 4.0, "text": "Массив имеет фиксированную длину."},
            {"id": "seg-000002", "start": 10.0, "end": 14.0, "text": "Покажем пример массива."},
            {"id": "seg-000003", "start": 25.0, "end": 29.0, "text": "На экране срез."},
            {"id": "seg-000004", "start": 40.0, "end": 44.0, "text": "Подпишитесь на канал."},
            {"id": "seg-000005", "start": 50.0, "end": 54.0, "text": "Вернемся к длине среза."},
        ],
    }


def result_for(unit: dict, *, block_type: str = "content") -> dict:
    source_ids = list(unit["core_segment_ids"])
    return {
        "schema_version": 2,
        "unit_id": unit["unit_id"],
        "status": "complete",
        "blocks": [{
            "local_id": "block-1",
            "type": block_type,
            "source_segment_ids": source_ids,
            "title": "Смысловой блок",
            "topic": "arrays-and-slices",
            "clean_text": "Очищенный текст блока.",
            "summary": "Краткое резюме.",
            "concepts": ["array"],
            "uncertainties": [],
        }],
    }


class StructureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.transcript = self.root / "transcript.json"
        self.work = self.root / "work"
        write_json(self.transcript, transcript_payload())

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def prepare(self) -> dict:
        return prepare_workspace(
            self.transcript,
            self.work,
            unit_seconds=20,
            context_seconds=6,
        )

    def write_all_results(self, manifest: dict) -> None:
        for index, unit in enumerate(manifest["units"]):
            block_type = "advertisement" if index == 2 else "content"
            write_json(self.work / unit["result_path"], result_for(unit, block_type=block_type))

    def test_prepare_assigns_every_core_segment_exactly_once(self) -> None:
        manifest = self.prepare()
        assigned = [segment_id for unit in manifest["units"] for segment_id in unit["core_segment_ids"]]
        self.assertEqual(
            assigned,
            [segment["id"] for segment in transcript_payload()["segments"]],
        )
        self.assertEqual(len(manifest["units"]), 3)
        second = json.loads((self.work / "units/unit-0002.json").read_text(encoding="utf-8"))
        self.assertEqual(second["expected_core_segment_ids"], ["seg-000003"])
        self.assertTrue(any(not segment["is_core"] for segment in second["segments"]))
        self.assertTrue((self.work / "INSTRUCTIONS.md").is_file())
        self.assertTrue((self.work / "RESULT_SCHEMA.json").is_file())

    def test_prepare_is_idempotent_but_rejects_different_settings(self) -> None:
        first = self.prepare()
        write_json(self.work / "RESULT_SCHEMA.json", {"stale": True})
        second = self.prepare()
        self.assertEqual(first, second)
        refreshed_schema = json.loads(
            (self.work / "RESULT_SCHEMA.json").read_text(encoding="utf-8")
        )
        self.assertEqual(
            refreshed_schema["properties"]["schema_version"]["type"],
            "integer",
        )
        with self.assertRaises(StructureError):
            prepare_workspace(self.transcript, self.work, unit_seconds=10, context_seconds=6)

    def test_status_and_next_report_pending_and_invalid(self) -> None:
        manifest = self.prepare()
        status = workspace_status(self.work)
        self.assertEqual(status["totals"], {"complete": 0, "pending": 3, "invalid": 0})
        self.assertEqual(next_unit(self.work)["unit_id"], "unit-0001")

        bad_result = result_for(manifest["units"][0])
        bad_result["blocks"][0]["source_segment_ids"] = []
        write_json(self.work / manifest["units"][0]["result_path"], bad_result)
        item = next_unit(self.work)
        self.assertEqual(item["status"], "invalid")
        self.assertTrue(any("Missing core" in issue for issue in item["issues"]))

    def test_validation_rejects_duplicate_and_context_ids(self) -> None:
        manifest = self.prepare()
        unit = manifest["units"][0]
        result = result_for(unit)
        result["blocks"][0]["source_segment_ids"].extend([unit["core_segment_ids"][0], "seg-000003"])
        issues = validate_unit_result(unit, result)
        self.assertTrue(any("non-core" in issue for issue in issues))
        self.assertTrue(any("Duplicated" in issue for issue in issues))

    def test_assemble_emits_lesson_source_and_exact_coverage(self) -> None:
        manifest = self.prepare()
        self.write_all_results(manifest)
        self.assertTrue(validate_workspace(self.work)["valid"])

        output = self.root / "compiled"
        summary = assemble_workspace(self.work, output)
        self.assertEqual(summary["blocks"], 3)
        self.assertTrue(summary["coverage"]["complete"])
        self.assertFalse((output / "claims.json").exists())
        source = (output / "source.md").read_text(encoding="utf-8")
        self.assertEqual(source.count("## Смысловой блок"), 2)
        self.assertNotIn("seg-000005", source)

    def test_result_schema_is_compatible_with_strict_structured_output(self) -> None:
        def inspect(node: object) -> None:
            if isinstance(node, dict):
                if "const" in node or "enum" in node:
                    self.assertIn("type", node)
                if node.get("type") == "object":
                    self.assertIs(node.get("additionalProperties"), False)
                    self.assertEqual(
                        set(node.get("required", [])),
                        set(node.get("properties", {})),
                    )
                for value in node.values():
                    inspect(value)
            elif isinstance(node, list):
                for value in node:
                    inspect(value)

        inspect(result_schema())


    def test_prepare_preserves_order_when_segment_midpoints_overlap(self) -> None:
        overlap_transcript = self.root / "overlap.json"
        overlap_work = self.root / "overlap-work"
        write_json(overlap_transcript, {
            "schema_version": 1,
            "status": "complete",
            "source": {"filename": "overlap.mp4"},
            "segments": [
                {
                    "id": "seg-000001",
                    "start": 0.0,
                    "end": 1.0,
                    "text": "Начало.",
                },
                {
                    "id": "seg-000002",
                    "start": 590.0,
                    "end": 610.0,
                    "text": "Длинный перекрывающийся сегмент.",
                },
                {
                    "id": "seg-000003",
                    "start": 599.0,
                    "end": 600.0,
                    "text": "Короткий соседний сегмент.",
                },
            ],
        })

        manifest = prepare_workspace(
            overlap_transcript,
            overlap_work,
            unit_seconds=600,
            context_seconds=30,
        )

        assigned = [
            segment_id
            for unit in manifest["units"]
            for segment_id in unit["core_segment_ids"]
        ]
        self.assertEqual(
            assigned,
            ["seg-000001", "seg-000002", "seg-000003"],
        )

    def test_prepare_recovers_known_partial_workspace(self) -> None:
        stale_unit = self.work / "units" / "unit-0001.json"
        write_json(stale_unit, {"stale": True})

        manifest = self.prepare()

        self.assertEqual(len(manifest["units"]), 3)
        refreshed = json.loads(stale_unit.read_text(encoding="utf-8"))
        self.assertEqual(refreshed["unit_id"], "unit-0001")
        self.assertTrue((self.work / "manifest.json").is_file())

    def test_prepare_still_rejects_unknown_partial_workspace_files(self) -> None:
        self.work.mkdir()
        (self.work / "user-notes.txt").write_text("keep", encoding="utf-8")

        with self.assertRaisesRegex(StructureError, "unknown entries"):
            self.prepare()


if __name__ == "__main__":
    unittest.main()
