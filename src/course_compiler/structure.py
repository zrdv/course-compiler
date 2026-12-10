from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from course_compiler.transcription import atomic_write_json, format_timestamp, load_json, utc_now

SCHEMA_VERSION = 2
WORKSPACE_KIND = "course-compiler-structure-workspace"

BLOCK_TYPES = {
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
SOURCE_BLOCK_TYPES = {
    "content", "example", "question", "answer", "uncertain", "visual_gap"
}


class StructureError(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        temporary.write_text(value, encoding="utf-8")
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _require_string(value: Any, name: str, *, nullable: bool = False) -> None:
    if nullable and value is None:
        return
    if not isinstance(value, str):
        raise StructureError(f"{name} must be a string")


def _validate_transcript(document: dict[str, Any]) -> list[dict[str, Any]]:
    if document.get("schema_version") != 1:
        raise StructureError("Only transcript schema_version 1 is supported")
    if document.get("status") != "complete":
        raise StructureError("Transcript must have status 'complete'")
    segments = document.get("segments")
    if not isinstance(segments, list) or not segments:
        raise StructureError("Transcript must contain at least one segment")

    seen: set[str] = set()
    previous_start = -1.0
    for index, segment in enumerate(segments):
        if not isinstance(segment, dict):
            raise StructureError(f"segments[{index}] must be an object")
        segment_id = segment.get("id")
        if not isinstance(segment_id, str) or not segment_id:
            raise StructureError(f"segments[{index}].id must be a non-empty string")
        if segment_id in seen:
            raise StructureError(f"Duplicate transcript segment id: {segment_id}")
        seen.add(segment_id)
        try:
            start = float(segment["start"])
            end = float(segment["end"])
        except (KeyError, TypeError, ValueError) as error:
            raise StructureError(f"Invalid timestamps for {segment_id}") from error
        if start < 0 or end < start or start < previous_start:
            raise StructureError(f"Invalid or unordered timestamps for {segment_id}")
        previous_start = start
        if not isinstance(segment.get("text"), str):
            raise StructureError(f"{segment_id}.text must be a string")
    return segments


def _instructions() -> str:
    return """# Course Compiler: semantic worker instructions

Process exactly one file from units/ at a time and produce the matching JSON
result. The caller stores it under results/. Do not modify workspace files and
do not combine several units in one model context.

Rules:

1. Assign every segment marked is_core=true to exactly one semantic block.
2. Context segments are supplied only to understand boundaries. Never include
   their IDs in source_segment_ids.
3. Group adjacent core segments into coherent blocks. Preserve their order.
4. Correct punctuation and obvious recognition mistakes, but do not invent
   facts absent from the source.
5. Use visual_gap when the source refers to a figure, diagram, code listing, or
   screen that is not present in the extracted text and that missing visual is
   necessary to understand the point. Describe the missing evidence.
6. Use uncertain when the transcript itself is ambiguous.
7. Administrative, advertising, and off-topic speech must still be represented
   by a block so source coverage remains complete.
8. Keep source segment IDs on every block and uncertainty.
9. Output valid JSON matching RESULT_SCHEMA.json, with status set to complete.
"""


def result_schema() -> dict[str, Any]:
    uncertainty = {
        "type": "object",
        "required": ["reason", "source_segment_ids"],
        "additionalProperties": False,
        "properties": {
            "reason": {"type": "string"},
            "source_segment_ids": {"type": "array", "items": {"type": "string"}},
        },
    }
    block = {
        "type": "object",
        "required": [
            "local_id", "type", "source_segment_ids", "title", "topic",
            "clean_text", "summary", "concepts", "uncertainties",
        ],
        "additionalProperties": False,
        "properties": {
            "local_id": {"type": "string"},
            "type": {"type": "string", "enum": sorted(BLOCK_TYPES)},
            "source_segment_ids": {"type": "array", "items": {"type": "string"}},
            "title": {"type": "string"},
            "topic": {"type": ["string", "null"]},
            "clean_text": {"type": "string"},
            "summary": {"type": "string"},
            "concepts": {"type": "array", "items": {"type": "string"}},
            "uncertainties": {"type": "array", "items": uncertainty},
        },
    }
    return {
        "type": "object",
        "required": ["schema_version", "unit_id", "status", "blocks"],
        "additionalProperties": False,
        "properties": {
            "schema_version": {"type": "integer", "const": SCHEMA_VERSION},
            "unit_id": {"type": "string"},
            "status": {"type": "string", "const": "complete"},
            "blocks": {"type": "array", "items": block},
        },
    }


def prepare_workspace(
    transcript_path: Path,
    work_dir: Path,
    *,
    unit_seconds: float = 600.0,
    context_seconds: float = 30.0,
) -> dict[str, Any]:
    if unit_seconds <= 0 or context_seconds < 0:
        raise StructureError("Unit seconds must be positive and context non-negative")
    transcript_path = transcript_path.expanduser().resolve()
    work_dir = work_dir.expanduser().resolve()
    if not transcript_path.is_file():
        raise StructureError(f"Transcript does not exist: {transcript_path}")

    document = load_json(transcript_path)
    segments = _validate_transcript(document)
    fingerprint = _sha256(transcript_path)
    manifest_path = work_dir / "manifest.json"
    settings = {
        "unit_seconds": float(unit_seconds),
        "context_seconds": float(context_seconds),
    }
    if manifest_path.exists():
        existing = load_json(manifest_path)
        if (
            existing.get("kind") == WORKSPACE_KIND
            and existing.get("schema_version") == SCHEMA_VERSION
            and existing.get("transcript", {}).get("sha256") == fingerprint
            and existing.get("settings") == settings
        ):
            atomic_write_json(work_dir / "RESULT_SCHEMA.json", result_schema())
            _atomic_write_text(
                work_dir / "INSTRUCTIONS.md", _instructions()
            )
            return existing
        raise StructureError("Workspace exists but belongs to another transcript or settings")
    if work_dir.exists() and any(work_dir.iterdir()):
        generated_entries = {
            "units",
            "results",
            "RESULT_SCHEMA.json",
            "INSTRUCTIONS.md",
        }
        unexpected = sorted(
            child.name
            for child in work_dir.iterdir()
            if child.name not in generated_entries
        )
        if unexpected:
            raise StructureError(
                "Refusing to overwrite non-empty directory containing unknown "
                f"entries: {', '.join(unexpected)}"
            )

    first_start = float(segments[0]["start"])
    last_end = max(float(segment["end"]) for segment in segments)
    units: list[dict[str, Any]] = []
    assigned_ids: list[str] = []
    sequence = 1
    cursor = first_start
    while cursor < last_end:
        core_end = min(last_end, cursor + unit_seconds)
        core = []
        visible = []
        context_start = max(first_start, cursor - context_seconds)
        context_end = min(last_end, core_end + context_seconds)
        for segment in segments:
            segment_start = float(segment["start"])
            midpoint = (float(segment["start"]) + float(segment["end"])) / 2
            is_core = cursor <= segment_start < core_end or (
                core_end == last_end and segment_start == last_end
            )
            if is_core:
                core.append(segment)
            if context_start <= midpoint <= context_end:
                visible.append(dict(segment) | {"is_core": is_core})
        if core:
            unit_id = f"unit-{sequence:04d}"
            core_ids = [str(segment["id"]) for segment in core]
            assigned_ids.extend(core_ids)
            payload = {
                "schema_version": SCHEMA_VERSION,
                "unit_id": unit_id,
                "sequence": sequence,
                "core": {
                    "start": round(cursor, 3),
                    "end": round(core_end, 3),
                    "start_timestamp": format_timestamp(cursor),
                    "end_timestamp": format_timestamp(core_end),
                },
                "context": {
                    "start": round(context_start, 3),
                    "end": round(context_end, 3),
                },
                "expected_core_segment_ids": core_ids,
                "segments": visible,
                "result_path": f"results/{unit_id}.json",
            }
            units.append({
                "unit_id": unit_id,
                "sequence": sequence,
                "unit_path": f"units/{unit_id}.json",
                "result_path": f"results/{unit_id}.json",
                "core_segment_ids": core_ids,
                "core_start": round(cursor, 3),
                "core_end": round(core_end, 3),
            })
            work_dir.mkdir(parents=True, exist_ok=True)
            atomic_write_json(work_dir / "units" / f"{unit_id}.json", payload)
            sequence += 1
        cursor = core_end

    transcript_ids = [str(segment["id"]) for segment in segments]
    if assigned_ids != transcript_ids:
        raise StructureError("Internal error: unit plan does not cover transcript exactly")

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "kind": WORKSPACE_KIND,
        "created_at": utc_now(),
        "transcript": {
            "path": str(transcript_path),
            "sha256": fingerprint,
            "segments_count": len(segments),
            "source": document.get("source"),
        },
        "settings": settings,
        "units": units,
    }
    (work_dir / "results").mkdir(parents=True, exist_ok=True)
    atomic_write_json(work_dir / "RESULT_SCHEMA.json", result_schema())
    _atomic_write_text(work_dir / "INSTRUCTIONS.md", _instructions())
    atomic_write_json(manifest_path, manifest)
    return manifest


def load_workspace(work_dir: Path) -> tuple[Path, dict[str, Any]]:
    resolved = work_dir.expanduser().resolve()
    manifest_path = resolved / "manifest.json"
    if not manifest_path.is_file():
        raise StructureError(f"Not a structure workspace: {resolved}")
    manifest = load_json(manifest_path)
    if manifest.get("kind") != WORKSPACE_KIND:
        raise StructureError(f"Unexpected workspace kind in {manifest_path}")
    return resolved, manifest


def _string_list(value: Any, name: str, issues: list[str]) -> list[str]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        issues.append(f"{name} must be an array of strings")
        return []
    return value


def validate_unit_result(unit: dict[str, Any], result: dict[str, Any]) -> list[str]:
    issues: list[str] = []
    unit_id = str(unit["unit_id"])
    expected = list(unit["core_segment_ids"])
    expected_set = set(expected)

    if result.get("schema_version") != SCHEMA_VERSION:
        issues.append(f"schema_version must be {SCHEMA_VERSION}")
    if result.get("unit_id") != unit_id:
        issues.append(f"unit_id must be {unit_id}")
    if result.get("status") != "complete":
        issues.append("status must be complete")
    blocks = result.get("blocks")
    if not isinstance(blocks, list):
        return issues + ["blocks must be an array"]

    assigned: list[str] = []
    local_ids: set[str] = set()
    for block_index, block in enumerate(blocks):
        prefix = f"blocks[{block_index}]"
        if not isinstance(block, dict):
            issues.append(f"{prefix} must be an object")
            continue
        local_id = block.get("local_id")
        if not isinstance(local_id, str) or not local_id:
            issues.append(f"{prefix}.local_id must be a non-empty string")
        elif local_id in local_ids:
            issues.append(f"Duplicate local_id: {local_id}")
        else:
            local_ids.add(local_id)

        block_type = block.get("type")
        if block_type not in BLOCK_TYPES:
            issues.append(f"{prefix}.type is invalid")
        source_ids = _string_list(
            block.get("source_segment_ids"), f"{prefix}.source_segment_ids", issues
        )
        if not source_ids:
            issues.append(f"{prefix}.source_segment_ids must not be empty")
        assigned.extend(source_ids)
        unknown = set(source_ids) - expected_set
        if unknown:
            issues.append(f"{prefix} contains non-core IDs: {', '.join(sorted(unknown))}")

        for field in ("title", "clean_text", "summary"):
            try:
                _require_string(block.get(field), f"{prefix}.{field}")
            except StructureError as error:
                issues.append(str(error))
        try:
            _require_string(block.get("topic"), f"{prefix}.topic", nullable=True)
        except StructureError as error:
            issues.append(str(error))
        if block_type in SOURCE_BLOCK_TYPES and not block.get("clean_text"):
            issues.append(f"{prefix}.clean_text must not be empty for {block_type}")
        _string_list(block.get("concepts"), f"{prefix}.concepts", issues)

        uncertainties = block.get("uncertainties")
        if not isinstance(uncertainties, list):
            issues.append(f"{prefix}.uncertainties must be an array")
        else:
            for uncertainty_index, uncertainty in enumerate(uncertainties):
                uncertainty_prefix = f"{prefix}.uncertainties[{uncertainty_index}]"
                if not isinstance(uncertainty, dict):
                    issues.append(f"{uncertainty_prefix} must be an object")
                    continue
                if not isinstance(uncertainty.get("reason"), str) or not uncertainty.get("reason"):
                    issues.append(f"{uncertainty_prefix}.reason must be a non-empty string")
                uncertainty_ids = uncertainty.get("source_segment_ids", source_ids)
                uncertainty_ids = _string_list(
                    uncertainty_ids, f"{uncertainty_prefix}.source_segment_ids", issues
                )
                if not set(uncertainty_ids).issubset(set(source_ids)):
                    issues.append(f"{uncertainty_prefix} cites IDs outside its block")

    counts = {segment_id: assigned.count(segment_id) for segment_id in expected}
    missing = [segment_id for segment_id, count in counts.items() if count == 0]
    duplicated = [segment_id for segment_id, count in counts.items() if count > 1]
    if missing:
        issues.append(f"Missing core segment IDs: {', '.join(missing)}")
    if duplicated:
        issues.append(f"Duplicated core segment IDs: {', '.join(duplicated)}")
    if not missing and not duplicated and assigned != expected:
        issues.append("Core segment IDs must preserve transcript order")
    return issues


def workspace_status(work_dir: Path) -> dict[str, Any]:
    root, manifest = load_workspace(work_dir)
    units_status: list[dict[str, Any]] = []
    totals = {"complete": 0, "pending": 0, "invalid": 0}
    for unit in manifest.get("units", []):
        result_path = root / unit["result_path"]
        issues: list[str] = []
        if not result_path.is_file():
            status = "pending"
        else:
            try:
                result = load_json(result_path)
                issues = validate_unit_result(unit, result)
            except (OSError, ValueError, json.JSONDecodeError) as error:
                issues = [f"Cannot read result: {error}"]
            status = "invalid" if issues else "complete"
        totals[status] += 1
        units_status.append({
            "unit_id": unit["unit_id"],
            "status": status,
            "result_path": str(result_path),
            "issues": issues,
        })
    return {"work_dir": str(root), "totals": totals, "units": units_status}


def next_unit(work_dir: Path) -> dict[str, Any] | None:
    root, manifest = load_workspace(work_dir)
    status = workspace_status(root)
    by_id = {item["unit_id"]: item for item in status["units"]}
    for wanted_status in ("invalid", "pending"):
        for unit in manifest["units"]:
            item = by_id[unit["unit_id"]]
            if item["status"] == wanted_status:
                return {
                    **item,
                    "unit_path": str(root / unit["unit_path"]),
                    "instructions_path": str(root / "INSTRUCTIONS.md"),
                    "schema_path": str(root / "RESULT_SCHEMA.json"),
                }
    return None


def validate_workspace(work_dir: Path) -> dict[str, Any]:
    root, manifest = load_workspace(work_dir)
    transcript_path = Path(manifest["transcript"]["path"])
    global_issues: list[str] = []
    if not transcript_path.is_file():
        global_issues.append(f"Transcript no longer exists: {transcript_path}")
    elif _sha256(transcript_path) != manifest["transcript"]["sha256"]:
        global_issues.append("Transcript changed after workspace preparation")
    status = workspace_status(root)
    valid = not global_issues and status["totals"]["pending"] == 0 and status["totals"]["invalid"] == 0
    return {
        "valid": valid,
        "global_issues": global_issues,
        "totals": status["totals"],
        "units": status["units"],
    }


def _segment_times(segment_ids: list[str], segment_map: dict[str, dict[str, Any]]) -> tuple[float, float]:
    segments = [segment_map[segment_id] for segment_id in segment_ids]
    return (
        min(float(segment["start"]) for segment in segments),
        max(float(segment["end"]) for segment in segments),
    )


def _segment_locations(
    segment_ids: list[str],
    segment_map: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    locations: list[dict[str, Any]] = []
    seen: set[str] = set()
    for segment_id in segment_ids:
        locator = segment_map[segment_id].get("locator")
        if not isinstance(locator, dict):
            continue
        identity = str(locator.get("citation") or json.dumps(locator, sort_keys=True))
        if identity not in seen:
            locations.append(dict(locator))
            seen.add(identity)
    return locations

def assemble_workspace(work_dir: Path, output_dir: Path) -> dict[str, Any]:
    root, manifest = load_workspace(work_dir)
    validation = validate_workspace(root)
    if not validation["valid"]:
        summary = validation["totals"]
        raise StructureError(
            "Workspace is not ready: "
            f"{summary['pending']} pending, {summary['invalid']} invalid; "
            + "; ".join(validation["global_issues"])
        )

    transcript = load_json(Path(manifest["transcript"]["path"]))
    segment_map = {str(item["id"]): item for item in transcript["segments"]}
    blocks_output: list[dict[str, Any]] = []
    uncertainties_output: list[dict[str, Any]] = []

    for unit in manifest["units"]:
        result = load_json(root / unit["result_path"])
        for source_block in result["blocks"]:
            block_id = f"block-{len(blocks_output) + 1:05d}"
            source_ids = list(source_block["source_segment_ids"])
            start, end = _segment_times(source_ids, segment_map)
            block = {
                "id": block_id,
                "unit_id": unit["unit_id"],
                **source_block,
                "start": round(start, 3),
                "end": round(end, 3),
                "start_timestamp": format_timestamp(start),
                "end_timestamp": format_timestamp(end),
            }
            source_locations = _segment_locations(source_ids, segment_map)
            if source_locations:
                block["source_locations"] = source_locations
            block_uncertainties = block.pop("uncertainties")
            blocks_output.append(block)

            for source_uncertainty in block_uncertainties:
                uncertainty_ids = list(
                    source_uncertainty.get("source_segment_ids", source_ids)
                )
                uncertainties_output.append({
                    "id": f"uncertainty-{len(uncertainties_output) + 1:05d}",
                    "block_id": block_id,
                    **source_uncertainty,
                    "source_segment_ids": uncertainty_ids,
                })

    expected_ids = [str(item["id"]) for item in transcript["segments"]]
    assigned_ids = [
        segment_id
        for block in blocks_output
        for segment_id in block["source_segment_ids"]
    ]
    coverage = {
        "schema_version": SCHEMA_VERSION,
        "transcript_sha256": manifest["transcript"]["sha256"],
        "expected_segments": len(expected_ids),
        "assigned_segments": len(assigned_ids),
        "missing_segment_ids": sorted(set(expected_ids) - set(assigned_ids)),
        "unknown_segment_ids": sorted(set(assigned_ids) - set(expected_ids)),
        "duplicated_segment_ids": sorted({
            segment_id for segment_id in assigned_ids if assigned_ids.count(segment_id) > 1
        }),
        "complete": assigned_ids == expected_ids,
    }
    if not coverage["complete"]:
        raise StructureError("Internal error: assembled coverage is not exact and ordered")

    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    common = {
        "schema_version": SCHEMA_VERSION,
        "created_at": utc_now(),
        "transcript": manifest["transcript"],
    }
    atomic_write_json(output_dir / "blocks.json", common | {"blocks": blocks_output})
    atomic_write_json(
        output_dir / "uncertainties.json",
        common | {"uncertainties": uncertainties_output},
    )
    atomic_write_json(output_dir / "coverage.json", coverage)

    markdown = ["# Structured lesson source", ""]
    for block in blocks_output:
        if block["type"] not in SOURCE_BLOCK_TYPES:
            continue
        title = block["title"] or block["type"].replace("_", " ").title()
        locations = block.get("source_locations", [])
        if locations:
            source_label = "; ".join(
                str(location.get("citation") or location)
                for location in locations
            )
        else:
            source_label = f"{block['start_timestamp']}–{block['end_timestamp']}"
        markdown.extend([
            f"## {title}",
            "",
            f"Source: {source_label} ({', '.join(block['source_segment_ids'])})",
            "",
            block["clean_text"],
            "",
        ])
    _atomic_write_text(output_dir / "source.md", "\n".join(markdown))
    return {
        "output_dir": str(output_dir),
        "blocks": len(blocks_output),
        "uncertainties": len(uncertainties_output),
        "coverage": coverage,
    }
