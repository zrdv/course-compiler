from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from course_compiler.transcription import atomic_write_json, load_json

PLAN_SCHEMA_VERSION = 1
PLANNING_WORKSPACE_VERSION = 1
PLANNING_BLOCK_TYPES = {
    "content",
    "example",
    "question",
    "answer",
    "administrative",
    "advertisement",
    "offtopic",
    "uncertain",
    "visual_gap",
}
TEACHING_IMPORTANCE = {"core", "supporting", "optional"}
EXCLUSION_REASONS = {"irrelevant", "uncertain", "duplicate"}


def _atomic_write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        temporary.write_text(value, encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _fingerprint(payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def planning_instructions() -> str:
    return """# Course Compiler: pedagogical planner

Create a new course lesson from the extracted source material. The source is
raw evidence about the subject and desired depth; it is not a script to retell.

Planning contract:

1. Extract the subject being taught and build the clearest prerequisite-first
   teaching order. You may freely reorder source blocks.
2. Do not imitate the author, preserve their speaking order, or reconstruct
   their narration. Produce an independent pedagogical course.
3. Preserve the useful technical depth of the source, but do not add a deeper
   syllabus merely because the model knows more about the subject.
4. Classify every source block exactly once: assign it to one teaching module
   or put it in excluded_blocks.
5. Exclude administration, advertising, transcript noise, duplicate material,
   and tangents that do not help teach the course subject.
6. Comparisons with other languages, technologies, or historical formats are
   optional by default. Keep them only when they are necessary to explain the
   target subject; otherwise exclude them or reduce them to optional material.
7. A module is a coherent chapter with one learning objective. Split it into
   2-4 small teaching steps when needed. Each step must explain one idea or a
   very tight group of related ideas, not dump every fact from a source window.
8. Every non-obvious term should have motivation and context before details.
9. Source block IDs inside steps must partition the module's source_block_ids.
   Do not repeat a block in several steps or modules.
10. Prerequisites may reference only earlier module local_ids.
11. check_goal describes the single conceptual understanding to verify after
    all steps of the module. It is not a programming exercise.
12. Return only JSON matching PLAN_SCHEMA.json.
"""


def planning_schema(source_fingerprint: str) -> dict[str, Any]:
    step = {
        "type": "object",
        "required": [
            "local_id",
            "title",
            "objective",
            "source_block_ids",
            "key_points",
        ],
        "additionalProperties": False,
        "properties": {
            "local_id": {"type": "string"},
            "title": {"type": "string"},
            "objective": {"type": "string"},
            "source_block_ids": {
                "type": "array",
                "items": {"type": "string"},
            },
            "key_points": {
                "type": "array",
                "items": {"type": "string"},
            },
        },
    }
    module = {
        "type": "object",
        "required": [
            "local_id",
            "title",
            "objective",
            "importance",
            "prerequisites",
            "source_block_ids",
            "steps",
            "check_goal",
        ],
        "additionalProperties": False,
        "properties": {
            "local_id": {"type": "string"},
            "title": {"type": "string"},
            "objective": {"type": "string"},
            "importance": {
                "type": "string",
                "enum": sorted(TEACHING_IMPORTANCE),
            },
            "prerequisites": {
                "type": "array",
                "items": {"type": "string"},
            },
            "source_block_ids": {
                "type": "array",
                "items": {"type": "string"},
            },
            "steps": {"type": "array", "items": step},
            "check_goal": {"type": "string"},
        },
    }
    exclusion = {
        "type": "object",
        "required": ["block_id", "classification", "reason"],
        "additionalProperties": False,
        "properties": {
            "block_id": {"type": "string"},
            "classification": {
                "type": "string",
                "enum": sorted(EXCLUSION_REASONS),
            },
            "reason": {"type": "string"},
        },
    }
    return {
        "type": "object",
        "required": [
            "schema_version",
            "source_fingerprint",
            "lesson_id",
            "title",
            "goal",
            "modules",
            "excluded_blocks",
        ],
        "additionalProperties": False,
        "properties": {
            "schema_version": {
                "type": "integer",
                "const": PLAN_SCHEMA_VERSION,
            },
            "source_fingerprint": {
                "type": "string",
                "const": source_fingerprint,
            },
            "lesson_id": {"type": "string"},
            "title": {"type": "string"},
            "goal": {"type": "string"},
            "modules": {"type": "array", "items": module},
            "excluded_blocks": {"type": "array", "items": exclusion},
        },
    }


def _planner_block(block: dict[str, Any]) -> dict[str, Any]:
    payload = {
        "id": str(block["id"]),
        "type": str(block.get("type") or "uncertain"),
        "title": str(block.get("title") or ""),
        "topic": block.get("topic"),
        "summary": str(block.get("summary") or ""),
        "concepts": [
            value
            for value in block.get("concepts", [])
            if isinstance(value, str)
        ],
        "clean_text": str(block.get("clean_text") or ""),
    }
    for field in (
        "start",
        "end",
        "start_timestamp",
        "end_timestamp",
        "source_locations",
    ):
        if field in block:
            payload[field] = block[field]
    return payload


def prepare_planning_workspace(
    lesson: dict[str, Any],
    blocks: list[dict[str, Any]],
    work_dir: Path,
    *,
    course_hint: str | None,
    source_type: str,
) -> dict[str, Any]:
    planning_blocks = [
        _planner_block(block)
        for block in blocks
        if block.get("type") in PLANNING_BLOCK_TYPES
    ]
    payload = {
        "workspace_version": PLANNING_WORKSPACE_VERSION,
        "lesson_id": str(lesson["id"]),
        "source_title": str(lesson["title"]),
        "course_hint": course_hint,
        "source_type": source_type,
        "blocks": planning_blocks,
    }
    source_fingerprint = _fingerprint(payload)
    payload["source_fingerprint"] = source_fingerprint
    work_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(work_dir / "PEDAGOGICAL_INPUT.json", payload)
    atomic_write_json(
        work_dir / "PLAN_SCHEMA.json",
        planning_schema(source_fingerprint),
    )
    _atomic_write_text(work_dir / "INSTRUCTIONS.md", planning_instructions())
    return payload


def _string_list(value: Any, name: str, issues: list[str]) -> list[str]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        issues.append(f"{name} must be an array of strings")
        return []
    return value


def validate_plan(planning_input: dict[str, Any], plan: dict[str, Any]) -> list[str]:
    issues: list[str] = []
    blocks = planning_input["blocks"]
    block_by_id = {str(block["id"]): block for block in blocks}
    expected_ids = list(block_by_id)

    if plan.get("schema_version") != PLAN_SCHEMA_VERSION:
        issues.append(f"schema_version must be {PLAN_SCHEMA_VERSION}")
    if plan.get("source_fingerprint") != planning_input["source_fingerprint"]:
        issues.append("source_fingerprint does not match the planning input")
    if plan.get("lesson_id") != planning_input["lesson_id"]:
        issues.append(f"lesson_id must be {planning_input['lesson_id']}")
    for field in ("title", "goal"):
        if not isinstance(plan.get(field), str) or not plan.get(field, "").strip():
            issues.append(f"{field} must be a non-empty string")

    modules = plan.get("modules")
    if not isinstance(modules, list) or not modules:
        return issues + ["modules must be a non-empty array"]

    assigned: list[str] = []
    module_ids: list[str] = []
    for module_index, module in enumerate(modules):
        prefix = f"modules[{module_index}]"
        if not isinstance(module, dict):
            issues.append(f"{prefix} must be an object")
            continue
        local_id = module.get("local_id")
        if not isinstance(local_id, str) or not local_id:
            issues.append(f"{prefix}.local_id must be a non-empty string")
            local_id = ""
        elif local_id in module_ids:
            issues.append(f"Duplicate module local_id: {local_id}")
        else:
            module_ids.append(local_id)
        for field in ("title", "objective", "check_goal"):
            if not isinstance(module.get(field), str) or not module.get(field, "").strip():
                issues.append(f"{prefix}.{field} must be a non-empty string")
        if module.get("importance") not in TEACHING_IMPORTANCE:
            issues.append(f"{prefix}.importance is invalid")

        prerequisites = _string_list(
            module.get("prerequisites"), f"{prefix}.prerequisites", issues
        )
        earlier_ids = set(module_ids[:-1] if local_id else module_ids)
        unknown_prerequisites = set(prerequisites) - earlier_ids
        if unknown_prerequisites:
            issues.append(
                f"{prefix}.prerequisites must reference earlier modules only: "
                + ", ".join(sorted(unknown_prerequisites))
            )

        source_ids = _string_list(
            module.get("source_block_ids"), f"{prefix}.source_block_ids", issues
        )
        if not source_ids:
            issues.append(f"{prefix}.source_block_ids must not be empty")
        assigned.extend(source_ids)
        unknown_ids = set(source_ids) - set(expected_ids)
        if unknown_ids:
            issues.append(
                f"{prefix} contains unknown block IDs: "
                + ", ".join(sorted(unknown_ids))
            )
        forbidden = {
            block_id
            for block_id in source_ids
            if block_by_id.get(block_id, {}).get("type")
            in {"administrative", "advertisement", "offtopic", "uncertain"}
        }
        if forbidden:
            issues.append(
                f"{prefix} includes non-teaching blocks: "
                + ", ".join(sorted(forbidden))
            )

        steps = module.get("steps")
        if not isinstance(steps, list) or not steps:
            issues.append(f"{prefix}.steps must be a non-empty array")
            continue
        step_assigned: list[str] = []
        step_ids: set[str] = set()
        for step_index, step in enumerate(steps):
            step_prefix = f"{prefix}.steps[{step_index}]"
            if not isinstance(step, dict):
                issues.append(f"{step_prefix} must be an object")
                continue
            step_id = step.get("local_id")
            if not isinstance(step_id, str) or not step_id:
                issues.append(f"{step_prefix}.local_id must be a non-empty string")
            elif step_id in step_ids:
                issues.append(f"Duplicate step local_id in {prefix}: {step_id}")
            else:
                step_ids.add(step_id)
            for field in ("title", "objective"):
                if not isinstance(step.get(field), str) or not step.get(field, "").strip():
                    issues.append(f"{step_prefix}.{field} must be a non-empty string")
            step_source_ids = _string_list(
                step.get("source_block_ids"),
                f"{step_prefix}.source_block_ids",
                issues,
            )
            if not step_source_ids:
                issues.append(f"{step_prefix}.source_block_ids must not be empty")
            step_assigned.extend(step_source_ids)
            key_points = _string_list(
                step.get("key_points"), f"{step_prefix}.key_points", issues
            )
            if not key_points:
                issues.append(f"{step_prefix}.key_points must not be empty")
            if len(key_points) > 4:
                issues.append(f"{step_prefix}.key_points must contain at most 4 items")
        if step_assigned != source_ids:
            issues.append(
                f"{prefix}.steps must partition source_block_ids in the same order"
            )

    excluded = plan.get("excluded_blocks")
    if not isinstance(excluded, list):
        return issues + ["excluded_blocks must be an array"]
    for exclusion_index, exclusion in enumerate(excluded):
        prefix = f"excluded_blocks[{exclusion_index}]"
        if not isinstance(exclusion, dict):
            issues.append(f"{prefix} must be an object")
            continue
        block_id = exclusion.get("block_id")
        if not isinstance(block_id, str) or not block_id:
            issues.append(f"{prefix}.block_id must be a non-empty string")
        else:
            assigned.append(block_id)
            if block_id not in block_by_id:
                issues.append(f"{prefix}.block_id is unknown: {block_id}")
        if exclusion.get("classification") not in EXCLUSION_REASONS:
            issues.append(f"{prefix}.classification is invalid")
        if not isinstance(exclusion.get("reason"), str) or not exclusion.get("reason", "").strip():
            issues.append(f"{prefix}.reason must be a non-empty string")

    counts = {block_id: assigned.count(block_id) for block_id in expected_ids}
    missing = [block_id for block_id, count in counts.items() if count == 0]
    duplicated = [block_id for block_id, count in counts.items() if count > 1]
    if missing:
        issues.append("Unclassified source blocks: " + ", ".join(missing))
    if duplicated:
        issues.append("Source blocks classified more than once: " + ", ".join(duplicated))
    return issues


def load_valid_plan(work_dir: Path, planning_input: dict[str, Any]) -> dict[str, Any] | None:
    plan_path = work_dir / "plan.json"
    if not plan_path.is_file():
        return None
    try:
        plan = load_json(plan_path)
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    return plan if not validate_plan(planning_input, plan) else None
