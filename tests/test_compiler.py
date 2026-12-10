from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path

from course_compiler.compiler import (
    CompileError,
    _build_modules,
    compile_course,
    discover_videos,
)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


class FakeRunner:
    def __init__(self, *, invalid_first_codex_result: bool = False) -> None:
        self.calls: list[list[str]] = []
        self.transcribe_calls = 0
        self.codex_calls = 0
        self.invalid_first_codex_result = invalid_first_codex_result

    def __call__(self, command: list[str], cwd: Path) -> None:
        self.calls.append(command)
        if "transcribe" in command:
            self.transcribe_calls += 1
            output = Path(command[command.index("--output") + 1])
            video = Path(command[command.index("transcribe") + 1])
            write_json(output, {
                "schema_version": 1,
                "status": "complete",
                "source": {"path": str(video), "filename": video.name},
                "segments": [
                    {
                        "id": "seg-000001",
                        "start": 0.0,
                        "end": 4.0,
                        "text": f"Введение в тему {video.stem}.",
                    },
                    {
                        "id": "seg-000002",
                        "start": 10.0,
                        "end": 14.0,
                        "text": "Рассмотрим основной пример.",
                    },
                ],
            })
            return

        if command[0] == "fake-codex":
            self.codex_calls += 1
            output = Path(command[command.index("--output-last-message") + 1])
            if self.invalid_first_codex_result and self.codex_calls == 1:
                write_json(output, {"invalid": True})
                return
            if "PEDAGOGICAL_INPUT.json" in command[-1]:
                planning_input = json.loads(
                    (cwd / "PEDAGOGICAL_INPUT.json").read_text(encoding="utf-8")
                )
                teaching = [
                    block
                    for block in planning_input["blocks"]
                    if block["type"]
                    not in {
                        "administrative",
                        "advertisement",
                        "offtopic",
                        "uncertain",
                    }
                ]
                excluded = [
                    block
                    for block in planning_input["blocks"]
                    if block not in teaching
                ]
                source_ids = [block["id"] for block in teaching]
                write_json(output, {
                    "schema_version": 1,
                    "source_fingerprint": planning_input["source_fingerprint"],
                    "lesson_id": planning_input["lesson_id"],
                    "title": planning_input["source_title"],
                    "goal": "Понять основную тему урока.",
                    "modules": [{
                        "local_id": "module-main",
                        "title": "Основная тема",
                        "objective": "Понять основной механизм.",
                        "importance": "core",
                        "prerequisites": [],
                        "source_block_ids": source_ids,
                        "steps": [{
                            "local_id": "step-main",
                            "title": "Механизм",
                            "objective": "Разобрать механизм по шагам.",
                            "source_block_ids": source_ids,
                            "key_points": ["Основная идея урока"],
                        }],
                        "check_goal": "Объяснить основную идею своими словами.",
                    }],
                    "excluded_blocks": [{
                        "block_id": block["id"],
                        "classification": (
                            "uncertain" if block["type"] == "uncertain" else "irrelevant"
                        ),
                        "reason": "Не относится к учебной цели.",
                    } for block in excluded],
                })
                return
            match = re.search(r"(units/unit-\d+\.json)", command[-1])
            if match is None:
                raise AssertionError(f"Unit path missing from prompt: {command[-1]}")
            unit = json.loads((cwd / match.group(1)).read_text(encoding="utf-8"))
            source_ids = unit["expected_core_segment_ids"]
            write_json(output, {
                "schema_version": 2,
                "unit_id": unit["unit_id"],
                "status": "complete",
                "blocks": [{
                    "local_id": "block-1",
                    "type": "content",
                    "source_segment_ids": source_ids,
                    "title": f"Тема {cwd.name}",
                    "topic": cwd.name,
                    "clean_text": "Очищенный учебный материал.",
                    "summary": "Краткое содержание урока.",
                    "concepts": [f"concept-{cwd.name}"],
                    "uncertainties": [],
                }],
            })
            return

        raise AssertionError(f"Unexpected command: {command}")


class CompilerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.course = self.root / "sample-course"
        self.course.mkdir()

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def add_video(self, name: str) -> Path:
        path = self.course / name
        path.write_bytes(b"mock video; never decoded")
        return path

    def test_discovers_supported_videos_in_natural_order(self) -> None:
        self.add_video("10-last.mp4")
        self.add_video("2-middle.MKV")
        self.add_video("01-first.mp4")
        (self.course / "notes.txt").write_text("ignore", encoding="utf-8")
        self.assertEqual(
            [path.name for path in discover_videos(self.course)],
            ["01-first.mp4", "2-middle.MKV", "10-last.mp4"],
        )

    def test_compile_builds_self_contained_tutor_and_resumes(self) -> None:
        self.add_video("02-second-topic.mp4")
        self.add_video("01-first-topic.mp4")
        runner = FakeRunner()

        summary = compile_course(
            self.course,
            course_hint="Тестовый курс",
            codex_executable="fake-codex",
            runner=runner,
        )

        output = self.course / "tutor-project"
        self.assertEqual(summary["lessons"], 2)
        self.assertEqual(runner.transcribe_calls, 2)
        self.assertEqual(runner.codex_calls, 4)
        for relative_path in (
            "AGENTS.md",
            "README.md",
            "course.json",
            "curriculum.json",
            "student/progress.json",
            "knowledge/lessons/lesson-001.json",
            "knowledge/lessons/lesson-002.json",
            "knowledge/sources/lesson-001.md",
            "knowledge/sources/lesson-002.md",
        ):
            self.assertTrue((output / relative_path).is_file(), relative_path)

        curriculum = json.loads(
            (output / "curriculum.json").read_text(encoding="utf-8")
        )
        self.assertEqual(curriculum["schema_version"], 3)
        self.assertEqual(
            [lesson["title"] for lesson in curriculum["lessons"]],
            ["first topic", "second topic"],
        )
        self.assertEqual(
            [lesson["module_count"] for lesson in curriculum["lessons"]],
            [1, 1],
        )
        self.assertTrue(
            all("concepts" not in lesson for lesson in curriculum["lessons"])
        )
        course = json.loads((output / "course.json").read_text(encoding="utf-8"))
        self.assertEqual(course["lesson_count"], 2)
        self.assertEqual(course["module_count"], 2)
        self.assertEqual(course["delivery"], "lecture_then_practice")
        self.assertEqual(course["construction"], "independent_pedagogical_course")

        instructions = (output / "AGENTS.md").read_text(encoding="utf-8")
        self.assertIn("Тестовый курс", instructions)
        self.assertIn("Начнём", instructions)
        self.assertIn("Teach the subject, not the source author", instructions)
        self.assertIn("exactly one current step per response", instructions)
        self.assertIn("follow-up question pauses advancement", instructions)
        self.assertIn("Give exactly one exercise", instructions)
        self.assertNotIn("after each important idea", instructions)

        progress_before = (output / "student/progress.json").read_text(encoding="utf-8")
        progress = json.loads(progress_before)
        self.assertEqual(progress["schema_version"], 3)
        self.assertEqual(progress["current"], {
            "lesson_id": "lesson-001",
            "module_id": "lesson-001-module-001",
            "step_index": 1,
            "phase": "lecture",
            "exercise_index": None,
        })
        self.assertEqual(
            progress["teaching_preferences"]["exercise_delivery"],
            "one_at_a_time",
        )

        compile_course(
            self.course,
            course_hint="Тестовый курс",
            codex_executable="fake-codex",
            runner=runner,
        )
        self.assertEqual(runner.transcribe_calls, 2)
        self.assertEqual(runner.codex_calls, 4)
        self.assertEqual(
            (output / "student/progress.json").read_text(encoding="utf-8"),
            progress_before,
        )

    def test_invalid_codex_result_is_retried(self) -> None:
        self.add_video("lesson.mp4")
        runner = FakeRunner(invalid_first_codex_result=True)
        compile_course(
            self.course,
            codex_executable="fake-codex",
            codex_retries=1,
            runner=runner,
        )
        self.assertEqual(runner.codex_calls, 3)

    def test_empty_folder_is_rejected(self) -> None:
        with self.assertRaises(CompileError):
            compile_course(self.course, runner=FakeRunner())

    def test_codex_runs_read_only_and_with_structured_output(self) -> None:
        self.add_video("lesson.mp4")
        runner = FakeRunner()
        compile_course(
            self.course,
            codex_executable="fake-codex",
            runner=runner,
        )
        command = next(call for call in runner.calls if call[0] == "fake-codex")
        self.assertIn("--ephemeral", command)
        self.assertEqual(command[command.index("--sandbox") + 1], "read-only")
        self.assertNotIn("--ask-for-approval", command)
        self.assertIn("--output-schema", command)
        self.assertIn("--output-last-message", command)

    def test_markdown_book_builds_separate_tutor_and_resumes(self) -> None:
        book = self.root / "go-concurrency.md"
        book.write_text(
            "# Goroutines\n\nA goroutine is a lightweight concurrent function.\n\n"
            "# Channels\n\nChannels coordinate goroutines.\n",
            encoding="utf-8",
        )
        runner = FakeRunner()

        summary = compile_course(
            book,
            course_hint="Конкурентность в Go",
            codex_executable="fake-codex",
            runner=runner,
        )

        output = self.root / "go-concurrency-tutor"
        self.assertEqual(summary["lessons"], 2)
        self.assertEqual(runner.transcribe_calls, 0)
        self.assertEqual(runner.codex_calls, 4)
        course = json.loads((output / "course.json").read_text(encoding="utf-8"))
        self.assertEqual(course["source_type"], "book")
        curriculum = json.loads(
            (output / "curriculum.json").read_text(encoding="utf-8")
        )
        self.assertEqual(
            [lesson["title"] for lesson in curriculum["lessons"]],
            ["Goroutines", "Channels"],
        )
        knowledge = json.loads(
            (output / "knowledge/lessons/lesson-001.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertIn("source_book", knowledge)
        self.assertNotIn("source_video", knowledge)
        source = (output / "knowledge/sources/lesson-001.md").read_text(
            encoding="utf-8"
        )
        self.assertIn("Goroutines, paragraph 1", source)
        self.assertNotIn("00:00:", source)

        compile_course(
            book,
            course_hint="Конкурентность в Go",
            codex_executable="fake-codex",
            runner=runner,
        )
        self.assertEqual(runner.transcribe_calls, 0)
        self.assertEqual(runner.codex_calls, 4)

    def test_mixed_video_and_book_is_rejected_before_any_command(self) -> None:
        self.add_video("lesson.mp4")
        (self.course / "book.md").write_text("# Book\n\nText.", encoding="utf-8")
        runner = FakeRunner()

        with self.assertRaisesRegex(CompileError, "Mixed input"):
            compile_course(self.course, runner=runner)

        self.assertEqual(runner.calls, [])
        self.assertFalse((self.course / ".course-compiler").exists())

    def test_multiple_books_are_rejected_before_any_command(self) -> None:
        (self.course / "one.md").write_text("# One\n\nText.", encoding="utf-8")
        (self.course / "two.txt").write_text("Text.", encoding="utf-8")
        runner = FakeRunner()

        with self.assertRaisesRegex(CompileError, "exactly one book"):
            compile_course(self.course, runner=runner)

        self.assertEqual(runner.calls, [])

    def test_modules_follow_pedagogical_plan_not_source_units(self) -> None:
        def block(
            block_id: str,
            unit_id: str,
            block_type: str,
            start: float,
            concept: str,
        ) -> dict:
            return {
                "id": block_id,
                "unit_id": unit_id,
                "type": block_type,
                "title": f"Title {block_id}",
                "summary": f"Summary {block_id}",
                "concepts": [concept],
                "start": start,
                "end": start + 10.0,
                "start_timestamp": f"00:00:{int(start):02d}.000",
                "end_timestamp": f"00:00:{int(start + 10):02d}.000",
            }

        blocks = [
            block("block-1", "unit-0001", "content", 0.0, "arrays"),
            block("block-2", "unit-0001", "example", 10.0, "copy"),
            block("block-3", "unit-0002", "advertisement", 20.0, "VPN"),
            block("block-4", "unit-0003", "content", 30.0, "slices"),
            block("block-5", "unit-0004", "uncertain", 40.0, "noise"),
        ]
        plan = {
            "modules": [
                {
                    "local_id": "slices",
                    "title": "Срезы",
                    "objective": "Понять срезы",
                    "importance": "core",
                    "prerequisites": [],
                    "source_block_ids": ["block-4"],
                    "steps": [{
                        "local_id": "slice-basics",
                        "title": "Основы срезов",
                        "objective": "Разобрать модель среза",
                        "source_block_ids": ["block-4"],
                        "key_points": ["Срез описывает диапазон элементов"],
                    }],
                    "check_goal": "Объяснить модель среза",
                },
                {
                    "local_id": "arrays",
                    "title": "Массивы",
                    "objective": "Понять копирование массивов",
                    "importance": "supporting",
                    "prerequisites": ["slices"],
                    "source_block_ids": ["block-1", "block-2"],
                    "steps": [{
                        "local_id": "array-copy",
                        "title": "Копирование",
                        "objective": "Разобрать копирование массивов",
                        "source_block_ids": ["block-1", "block-2"],
                        "key_points": ["Массив копируется как значение"],
                    }],
                    "check_goal": "Объяснить семантику копирования",
                },
            ],
            "excluded_blocks": [
                {"block_id": "block-3"},
                {"block_id": "block-5"},
            ],
        }
        modules = _build_modules("lesson-001", blocks, "video", plan)

        self.assertEqual(
            [module["id"] for module in modules],
            ["lesson-001-module-001", "lesson-001-module-002"],
        )
        self.assertEqual(
            [module["block_ids"] for module in modules],
            [["block-4"], ["block-1", "block-2"]],
        )
        self.assertEqual(
            [concept for module in modules for concept in module["concepts"]],
            ["slices", "arrays", "copy"],
        )
        self.assertEqual(
            modules[0]["source"]["start_timestamp"],
            "00:00:30.000",
        )
        self.assertEqual(modules[0]["steps"][0]["title"], "Основы срезов")


    def test_folder_with_one_book_uses_tutor_project_layout(self) -> None:
        (self.course / "book.txt").write_text(
            "Concurrency coordinates independent work.",
            encoding="utf-8",
        )
        runner = FakeRunner()

        summary = compile_course(
            self.course,
            codex_executable="fake-codex",
            runner=runner,
        )

        self.assertEqual(summary["output_dir"], str(self.course / "tutor-project"))
        self.assertEqual(summary["lessons"], 1)
        self.assertEqual(runner.transcribe_calls, 0)
        self.assertEqual(runner.codex_calls, 2)


if __name__ == "__main__":
    unittest.main()
