from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from course_compiler.planning import (
    planning_schema,
    prepare_planning_workspace,
    validate_plan,
)


class PlanningTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.blocks = [
            {
                "id": "block-001",
                "type": "content",
                "title": "SSO in another language",
                "topic": "strings",
                "summary": "An implementation tangent.",
                "concepts": ["SSO"],
                "clean_text": "Some runtimes use a small-string optimization.",
            },
            {
                "id": "block-002",
                "type": "content",
                "title": "UTF-8",
                "topic": "Go strings",
                "summary": "UTF-8 represents Unicode code points as bytes.",
                "concepts": ["UTF-8", "bytes"],
                "clean_text": "Go source code is UTF-8 and strings hold bytes.",
            },
            {
                "id": "block-003",
                "type": "administrative",
                "title": "Homework access",
                "topic": None,
                "summary": "Course administration.",
                "concepts": [],
                "clean_text": "Complete the homework before the next lesson.",
            },
        ]
        self.lesson = {"id": "lesson-001", "title": "Source strings lecture"}
        self.planning_input = prepare_planning_workspace(
            self.lesson,
            self.blocks,
            self.root,
            course_hint="Advanced Go",
            source_type="video",
        )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def valid_plan(self) -> dict:
        return {
            "schema_version": 1,
            "source_fingerprint": self.planning_input["source_fingerprint"],
            "lesson_id": "lesson-001",
            "title": "Strings and text in Go",
            "goal": "Understand how Go represents text.",
            "modules": [{
                "local_id": "text-model",
                "title": "Text and bytes",
                "objective": "Connect Unicode text to bytes in Go.",
                "importance": "core",
                "prerequisites": [],
                "source_block_ids": ["block-002"],
                "steps": [{
                    "local_id": "utf8",
                    "title": "Why UTF-8 matters",
                    "objective": "Explain the role of UTF-8 in Go.",
                    "source_block_ids": ["block-002"],
                    "key_points": ["Strings hold bytes", "UTF-8 encodes text"],
                }],
                "check_goal": "Distinguish bytes from Unicode code points.",
            }],
            "excluded_blocks": [
                {
                    "block_id": "block-001",
                    "classification": "irrelevant",
                    "reason": "Other-language implementation detail.",
                },
                {
                    "block_id": "block-003",
                    "classification": "irrelevant",
                    "reason": "Course administration.",
                },
            ],
        }

    def test_accepts_independent_plan_and_explicit_filtering(self) -> None:
        self.assertEqual(validate_plan(self.planning_input, self.valid_plan()), [])

    def test_rejects_administrative_block_inside_teaching_module(self) -> None:
        plan = self.valid_plan()
        plan["modules"][0]["source_block_ids"].append("block-003")
        plan["modules"][0]["steps"][0]["source_block_ids"].append("block-003")
        plan["excluded_blocks"] = plan["excluded_blocks"][:1]

        issues = validate_plan(self.planning_input, plan)

        self.assertTrue(any("non-teaching blocks" in issue for issue in issues))

    def test_rejects_source_block_used_twice(self) -> None:
        plan = self.valid_plan()
        plan["excluded_blocks"].append({
            "block_id": "block-002",
            "classification": "duplicate",
            "reason": "Incorrect duplicate classification.",
        })

        issues = validate_plan(self.planning_input, plan)

        self.assertTrue(any("more than once" in issue for issue in issues))

    def test_schema_is_compatible_with_strict_structured_output(self) -> None:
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

        inspect(planning_schema("fingerprint"))


if __name__ == "__main__":
    unittest.main()
