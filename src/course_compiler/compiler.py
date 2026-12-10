from __future__ import annotations

import json
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from course_compiler.books import BOOK_EXTENSIONS, BookError, chapter_document, extract_book
from course_compiler.planning import (
    load_valid_plan,
    prepare_planning_workspace,
    validate_plan,
)
from course_compiler.structure import (
    assemble_workspace,
    next_unit,
    prepare_workspace,
    validate_unit_result,
)
from course_compiler.transcription import atomic_write_json, load_json, utc_now

PROJECT_SCHEMA_VERSION = 3
COMPILE_SCHEMA_VERSION = 1
VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v"}
UNIVERSAL_TRANSCRIPTION_PROMPT = (
    "Учебная лекция. Точно сохраняй специальные термины, имена, числа, "
    "формулы и английские идентификаторы."
)

CommandRunner = Callable[[list[str], Path], None]


class CompileError(RuntimeError):
    pass


def natural_sort_key(path: Path) -> list[tuple[int, int | str]]:
    parts = re.split(r"(\d+)", path.name.casefold())
    return [
        (0, int(part)) if part.isdigit() else (1, part)
        for part in parts
        if part
    ]


def discover_videos(course_dir: Path) -> list[Path]:
    return sorted(
        (
            path.resolve()
            for path in course_dir.iterdir()
            if path.is_file() and path.suffix.casefold() in VIDEO_EXTENSIONS
        ),
        key=natural_sort_key,
    )


def discover_books(course_dir: Path) -> list[Path]:
    return sorted(
        (
            path.resolve()
            for path in course_dir.iterdir()
            if path.is_file() and path.suffix.casefold() in BOOK_EXTENSIONS
        ),
        key=natural_sort_key,
    )


def lesson_title(video: Path) -> str:
    value = re.sub(r"^\s*\d+[\s._-]*", "", video.stem)
    value = re.sub(r"[_-]+", " ", value)
    value = re.sub(r"\s+", " ", value).strip()
    return value or video.stem


def _atomic_write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        temporary.write_text(value, encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _default_runner(command: list[str], cwd: Path) -> None:
    try:
        subprocess.run(command, cwd=cwd, check=True)
    except FileNotFoundError as error:
        raise CompileError(f"Command is not installed: {command[0]}") from error
    except subprocess.CalledProcessError as error:
        raise CompileError(
            f"Command failed with exit code {error.returncode}: {command[0]}"
        ) from error


def _source_identity(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "path": str(path),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def _create_manifest(
    course_dir: Path,
    videos: list[Path],
    work_dir: Path,
    output_dir: Path,
    course_hint: str | None,
) -> dict[str, Any]:
    lessons = []
    for index, video in enumerate(videos, start=1):
        lesson_id = f"lesson-{index:03d}"
        lessons.append({
            "id": lesson_id,
            "title": lesson_title(video),
            "source": _source_identity(video),
            "status": "pending",
            "transcript": str(work_dir / "transcripts" / f"{lesson_id}.json"),
            "structure": str(work_dir / "structure" / lesson_id),
            "assembled": str(work_dir / "assembled" / lesson_id),
        })
    return {
        "schema_version": COMPILE_SCHEMA_VERSION,
        "kind": "course-compiler-run",
        "created_at": utc_now(),
        "updated_at": utc_now(),
        "course_dir": str(course_dir),
        "output_dir": str(output_dir),
        "course_hint": course_hint,
        "lessons": lessons,
    }


def _load_or_create_manifest(
    course_dir: Path,
    videos: list[Path],
    work_dir: Path,
    output_dir: Path,
    course_hint: str | None,
) -> dict[str, Any]:
    manifest_path = work_dir / "compile-manifest.json"
    expected_sources = [_source_identity(video) for video in videos]
    if manifest_path.is_file():
        manifest = load_json(manifest_path)
        actual_sources = [lesson.get("source") for lesson in manifest.get("lessons", [])]
        if (
            manifest.get("schema_version") != COMPILE_SCHEMA_VERSION
            or manifest.get("course_dir") != str(course_dir)
            or actual_sources != expected_sources
            or manifest.get("course_hint") != course_hint
        ):
            raise CompileError(
                "The course or settings changed. Use another --work-dir for a new run."
            )
        manifest["output_dir"] = str(output_dir)
        return manifest
    manifest = _create_manifest(
        course_dir, videos, work_dir, output_dir, course_hint
    )
    atomic_write_json(manifest_path, manifest)
    return manifest


def _save_manifest(work_dir: Path, manifest: dict[str, Any]) -> None:
    manifest["updated_at"] = utc_now()
    atomic_write_json(work_dir / "compile-manifest.json", manifest)


def _transcription_command(
    video: Path,
    transcript: Path,
    *,
    model: str,
    model_dir: Path,
    audio_cache_dir: Path,
    course_hint: str | None,
) -> list[str]:
    prompt = UNIVERSAL_TRANSCRIPTION_PROMPT
    if course_hint:
        prompt = f"{prompt} Тематика курса: {course_hint}."
    return [
        sys.executable,
        "-m",
        "course_compiler",
        "transcribe",
        str(video),
        "--output",
        str(transcript),
        "--model",
        model,
        "--model-dir",
        str(model_dir),
        "--audio-cache-dir",
        str(audio_cache_dir),
        "--initial-prompt",
        prompt,
    ]


def _codex_command(
    executable: str,
    structure_dir: Path,
    unit: dict[str, Any],
    temporary_result: Path,
) -> list[str]:
    unit_path = Path(unit["unit_path"])
    relative_unit = unit_path.relative_to(structure_dir)
    prompt = (
        f"Read INSTRUCTIONS.md and {relative_unit.as_posix()}. "
        f"Return only the semantic result JSON for {unit['unit_id']}. "
        "Do not modify files. Cover every core segment exactly once."
    )
    return [
        executable,
        "exec",
        "--ephemeral",
        "--sandbox",
        "read-only",
        "--skip-git-repo-check",
        "--cd",
        str(structure_dir),
        "--output-schema",
        str(structure_dir / "RESULT_SCHEMA.json"),
        "--output-last-message",
        str(temporary_result),
        prompt,
    ]


def process_structure_with_codex(
    structure_dir: Path,
    *,
    runner: CommandRunner,
    codex_executable: str,
    retries: int,
) -> int:
    processed = 0
    while True:
        unit_status = next_unit(structure_dir)
        if unit_status is None:
            return processed
        unit_path = Path(unit_status["unit_path"])
        unit = load_json(unit_path)
        result_path = Path(unit_status["result_path"])
        temporary = result_path.with_name(f".{result_path.name}.codex-output")
        last_issues: list[str] = []
        for attempt in range(1, retries + 2):
            temporary.unlink(missing_ok=True)
            runner(
                _codex_command(
                    codex_executable, structure_dir, unit_status, temporary
                ),
                structure_dir,
            )
            if not temporary.is_file():
                last_issues = ["Codex did not create its output file"]
            else:
                try:
                    candidate = load_json(temporary)
                    manifest = load_json(structure_dir / "manifest.json")
                    manifest_unit = next(
                        item
                        for item in manifest["units"]
                        if item["unit_id"] == unit["unit_id"]
                    )
                    last_issues = validate_unit_result(manifest_unit, candidate)
                    if not last_issues:
                        atomic_write_json(result_path, candidate)
                        temporary.unlink(missing_ok=True)
                        processed += 1
                        break
                except (OSError, ValueError, json.JSONDecodeError) as error:
                    last_issues = [str(error)]
            if attempt > retries:
                raise CompileError(
                    f"Codex returned an invalid result for {unit['unit_id']}: "
                    + "; ".join(last_issues)
                )


def _planning_codex_command(
    executable: str,
    planning_dir: Path,
    temporary_result: Path,
) -> list[str]:
    prompt = (
        "Read INSTRUCTIONS.md and PEDAGOGICAL_INPUT.json. Build an independent "
        "pedagogical course from the source topics and depth. Return only the "
        "lesson plan JSON. Classify every source block exactly once."
    )
    return [
        executable,
        "exec",
        "--ephemeral",
        "--sandbox",
        "read-only",
        "--skip-git-repo-check",
        "--cd",
        str(planning_dir),
        "--output-schema",
        str(planning_dir / "PLAN_SCHEMA.json"),
        "--output-last-message",
        str(temporary_result),
        prompt,
    ]


def process_lesson_plan_with_codex(
    lesson: dict[str, Any],
    blocks: list[dict[str, Any]],
    planning_dir: Path,
    *,
    course_hint: str | None,
    source_type: str,
    runner: CommandRunner,
    codex_executable: str,
    retries: int,
) -> dict[str, Any]:
    planning_input = prepare_planning_workspace(
        lesson,
        blocks,
        planning_dir,
        course_hint=course_hint,
        source_type=source_type,
    )
    existing = load_valid_plan(planning_dir, planning_input)
    if existing is not None:
        return existing

    result_path = planning_dir / "plan.json"
    temporary = planning_dir / ".plan.json.codex-output"
    last_issues: list[str] = []
    for attempt in range(1, retries + 2):
        temporary.unlink(missing_ok=True)
        runner(
            _planning_codex_command(
                codex_executable,
                planning_dir,
                temporary,
            ),
            planning_dir,
        )
        if not temporary.is_file():
            last_issues = ["Codex did not create its pedagogical plan output"]
        else:
            try:
                candidate = load_json(temporary)
                last_issues = validate_plan(planning_input, candidate)
                if not last_issues:
                    atomic_write_json(result_path, candidate)
                    temporary.unlink(missing_ok=True)
                    return candidate
            except (OSError, ValueError, json.JSONDecodeError) as error:
                last_issues = [str(error)]
        if attempt > retries:
            raise CompileError(
                f"Codex returned an invalid pedagogical plan for {lesson['id']}: "
                + "; ".join(last_issues)
            )

    raise CompileError(f"Failed to build pedagogical plan for {lesson['id']}")


def _unique_strings(values: list[str]) -> list[str]:
    result: list[str] = []
    for value in values:
        normalized = value.strip()
        if normalized and normalized not in result:
            result.append(normalized)
    return result


def _module_source(
    blocks: list[dict[str, Any]],
    source_type: str,
) -> dict[str, Any]:
    if source_type == "book":
        locations: list[dict[str, Any]] = []
        seen: set[str] = set()
        for block in blocks:
            for location in block.get("source_locations", []):
                if not isinstance(location, dict):
                    continue
                identity = str(location.get("citation") or location)
                if identity not in seen:
                    locations.append(location)
                    seen.add(identity)
        source: dict[str, Any] = {"type": "book"}
        if locations:
            source["start_location"] = locations[0]
            source["end_location"] = locations[-1]
        return source

    ordered = sorted(blocks, key=lambda block: float(block["start"]))
    first = ordered[0]
    last = max(ordered, key=lambda block: float(block["end"]))
    ranges: list[dict[str, Any]] = []
    for block in ordered:
        current = {
            "start": block["start"],
            "end": block["end"],
            "start_timestamp": block["start_timestamp"],
            "end_timestamp": block["end_timestamp"],
        }
        if ranges and float(current["start"]) - float(ranges[-1]["end"]) <= 45.0:
            ranges[-1]["end"] = current["end"]
            ranges[-1]["end_timestamp"] = current["end_timestamp"]
        else:
            ranges.append(current)
    return {
        "type": "video",
        "start": first["start"],
        "end": last["end"],
        "start_timestamp": first["start_timestamp"],
        "end_timestamp": last["end_timestamp"],
        "ranges": ranges,
    }


def _build_modules(
    lesson_id: str,
    blocks: list[dict[str, Any]],
    source_type: str,
    plan: dict[str, Any],
) -> list[dict[str, Any]]:
    block_by_id = {str(block["id"]): block for block in blocks}
    local_to_final = {
        str(module["local_id"]): f"{lesson_id}-module-{sequence:03d}"
        for sequence, module in enumerate(plan["modules"], start=1)
    }
    modules: list[dict[str, Any]] = []
    for sequence, planned_module in enumerate(plan["modules"], start=1):
        module_id = f"{lesson_id}-module-{sequence:03d}"
        block_ids = [str(value) for value in planned_module["source_block_ids"]]
        module_blocks = [block_by_id[block_id] for block_id in block_ids]
        concepts = _unique_strings([
            concept
            for block in module_blocks
            for concept in block.get("concepts", [])
            if isinstance(concept, str)
        ])
        steps: list[dict[str, Any]] = []
        learning_points: list[str] = []
        for step_sequence, planned_step in enumerate(
            planned_module["steps"], start=1
        ):
            key_points = _unique_strings(list(planned_step["key_points"]))
            learning_points.extend(key_points)
            steps.append({
                "id": f"{module_id}-step-{step_sequence:03d}",
                "sequence": step_sequence,
                "title": str(planned_step["title"]),
                "objective": str(planned_step["objective"]),
                "block_ids": [
                    str(value) for value in planned_step["source_block_ids"]
                ],
                "key_points": key_points,
            })
        modules.append({
            "id": module_id,
            "sequence": sequence,
            "title": str(planned_module["title"]),
            "objective": str(planned_module["objective"]),
            "importance": str(planned_module["importance"]),
            "prerequisites": [
                local_to_final[value]
                for value in planned_module["prerequisites"]
            ],
            "source": _module_source(module_blocks, source_type),
            "block_ids": block_ids,
            "learning_points": _unique_strings(learning_points),
            "concepts": concepts,
            "steps": steps,
            "check_goal": str(planned_module["check_goal"]),
        })
    return modules


def _collect_lesson(
    lesson: dict[str, Any],
    assembled_dir: Path,
) -> tuple[dict[str, Any], str]:
    blocks = load_json(assembled_dir / "blocks.json")["blocks"]
    uncertainties = load_json(assembled_dir / "uncertainties.json")["uncertainties"]
    plan = load_json(Path(lesson["plan"]))
    source_info = lesson["source"]
    source_type = "book" if source_info.get("type") == "book" else "video"
    modules = _build_modules(lesson["id"], blocks, source_type, plan)
    payload = {
        "schema_version": PROJECT_SCHEMA_VERSION,
        "id": lesson["id"],
        "title": plan["title"],
        "source_title": lesson["title"],
        "goal": plan["goal"],
        "source": source_info,
        "delivery": {
            "mode": "lecture_then_practice",
            "module_count": len(modules),
            "step_delivery": "one_at_a_time",
            "comprehension_checks_per_module": 1,
            "practice_delivery": "one_at_a_time",
        },
        "modules": modules,
        "excluded_material": plan["excluded_blocks"],
        "blocks": blocks,
        "uncertainties": uncertainties,
    }
    if source_type == "book":
        payload["source_book"] = source_info
    else:
        payload["source_video"] = source_info
    source = (assembled_dir / "source.md").read_text(encoding="utf-8")
    return payload, source


def _agents_instructions(title: str) -> str:
    return f"""# AI tutor instructions

You are the personal tutor for the course "{title}". Teach the complete course
as a sequence of lessons. Each source video is one lesson; a book chapter is one
lesson. Modules and steps inside a lesson are the authoritative pedagogical
sequence created by Course Compiler.

At the beginning of every conversation:

1. Read course.json, curriculum.json, and student/progress.json.
2. Locate the current lesson, module, step, and phase in progress.
3. Read only the current lesson file from knowledge/lessons. Do not load every
   lesson into context.
4. If this is the first session, briefly ask about the student's background,
   goal, and desired pace, then STOP and wait for the answer. Do not ask for a
   profile and begin lecturing in the same response.
5. Legacy progress files may contain current_lesson without current. Preserve
   their data and resume conservatively; never reset progress.

Role of the source:

- Teach the subject, not the source author. Never imitate the author's voice,
  reconstruct their narration, or preserve their speaking order.
- Source blocks define the useful topics, evidence, examples, and target depth.
  The pedagogical plan defines what to teach and in which order.
- Explain independently in the clearest prerequisite-first order. Generate your
  own examples when they make the idea clearer, while staying within the depth
  represented by the source.
- Do not introduce a deeper or broader syllabus merely because you know more.
- Material listed in excluded_material is deliberately outside this course.
  Do not reintroduce it unless the student explicitly asks.
- Comparisons with other languages, historical formats, and implementation
  trivia are not core by default. Use them only when the current step marks them
  as necessary context. Clearly label optional context as optional.
- Do not repeatedly say "the author says" or "in the video". Cite the original
  timestamp or book location only when the student asks for the source, when a
  disputed detail needs provenance, or when a visual gap matters.

Lecture contract:

- Default to explain-first teaching, not a Socratic interview.
- A module is a coherent chapter; a step is one conversational explanation.
  By default deliver exactly one current step per response. Do not dump all
  steps or all block facts at once.
- Start each step with why the idea matters and introduce unfamiliar terms in
  context. Explain one idea or a very tight group of related ideas in plain
  language. Do not recite key_points as a checklist.
- Do not ask a test question after every step. After a non-final step, stop at a
  natural boundary and invite the student to continue or ask about it.
- After the final step of a module, ask exactly one short comprehension question
  about the module's check_goal. It must concern the explanation just given.
  Do not ask the student to implement a function, solve a programming problem,
  complete a multi-part quiz, or predict a long code listing during lecture.
- A student follow-up question pauses advancement. Answer only that question in
  the current response. Do not append the next step or module. Keep the module
  open while the student expresses unresolved confusion.
- If the comprehension answer is correct or substantially correct and there is
  no unresolved question, give brief feedback and mark the module complete.
  STOP after a short preview of the next module; never append its lecture to the
  same response.
- If the answer exposes a real conceptual gap, explain that gap once. Ask at
  most one short confirmation question only when the misconception is central.
  Do not retest understood material with variations.
- A typo, imprecise wording, or minor arithmetic slip is not by itself a reason
  to start another drill.
- For visual_gap, identify the missing screen, figure, diagram, or listing and
  explain only what can safely be inferred from the extracted source.

Practice phase:

- Enter practice only after every lecture module in the lesson is complete.
- Briefly announce that the lecture is complete, then prepare several exercises
  that cover the lesson as a whole.
- Give exactly one exercise. Wait for the student's answer, evaluate it, and
  only then give the next exercise. Never reveal the whole exercise list.
- Programming tasks, code prediction, implementation, and interview-style edge
  cases belong here, not between lecture modules.
- Give a hint before a complete solution. After the planned exercises are done,
  mark the lesson complete and advance to the next lesson.

Navigation and progress:

- curriculum.json is the course map. The module IDs and their order are the
  source of truth for what remains.
- Track the current step_index, completed module IDs, current phase, completed
  lessons, exercise progress, durable weaknesses, and teaching preferences.
- Advance current.step_index after a step has actually been explained. A
  follow-up answer does not advance it. Keep the final step index while waiting
  for the module comprehension answer.
- When a module is passed, append its ID to completed_modules exactly once and
  move current.module_id to the next curriculum module and set step_index to 1.
  After the final module, set current.phase to practice, module_id to null, and
  step_index to null.
- Keep practice_progress keyed by lesson ID. Record its status, planned exercise
  count, current exercise index, and evaluated exercises. Store only the
  currently presented exercise; do not prewrite or expose all future prompts.
- After the final exercise, append the lesson ID to completed_lessons exactly
  once and move current to the first module of the next lesson.
- Update progress only when a module is completed, an exercise is evaluated, a
  session pauses, a preference changes, or a durable weakness is discovered.
  Do not append history for every ordinary answer.
- Never estimate coverage from a flat concepts list or source duration. Report
  remaining work from pedagogical modules and steps.
- Cite timestamps for videos and chapter/page/paragraph locations for books.
  Never present synthetic book offsets as timestamps.
- Follow an explicit request to speed up, slow down, switch to interview mode,
  pause, or skip optional detail immediately and persist that preference.
- Do not discuss Course Compiler internals unless the student asks.

When the user says "Начнём" or "Начнем", begin tutoring without asking them to
explain what this project is.
"""


def _project_readme(title: str) -> str:
    return f"""# {title}: AI tutor

Open this directory as a Codex project and say:

Начнём

The tutor teaches one lesson module at a time, asks one conceptual check after
each module, and delivers its small explanation steps one response at a time.
It teaches the subject in its own pedagogical order instead of retelling the
source author. Sequential exercises begin only after the lecture is complete.
Progress is shared across every lesson in this course project.
"""


def package_tutor_project(
    course_dir: Path,
    output_dir: Path,
    lessons: list[dict[str, Any]],
    *,
    course_hint: str | None,
) -> dict[str, Any]:
    source_name = course_dir.stem if course_dir.is_file() else course_dir.name
    title = course_hint or source_name.replace("-", " ").replace("_", " ")
    source_type = (
        "book"
        if lessons and lessons[0]["source"].get("type") == "book"
        else "video"
    )
    curriculum_lessons: list[dict[str, Any]] = []
    all_concepts: list[str] = []
    total_modules = 0
    first_module_id: str | None = None
    for lesson in lessons:
        assembled_dir = Path(lesson["assembled"])
        payload, source = _collect_lesson(lesson, assembled_dir)
        knowledge_path = output_dir / "knowledge" / "lessons" / f"{lesson['id']}.json"
        source_path = output_dir / "knowledge" / "sources" / f"{lesson['id']}.md"
        atomic_write_json(knowledge_path, payload)
        _atomic_write_text(source_path, source)

        compact_modules: list[dict[str, Any]] = []
        for module in payload["modules"]:
            if first_module_id is None:
                first_module_id = module["id"]
            total_modules += 1
            for concept in module["concepts"]:
                if concept not in all_concepts:
                    all_concepts.append(concept)
            compact_modules.append({
                "id": module["id"],
                "sequence": module["sequence"],
                "title": module["title"],
                "objective": module["objective"],
                "importance": module["importance"],
                "step_count": len(module["steps"]),
                "source": module["source"],
            })
        curriculum_lessons.append({
            "id": lesson["id"],
            "title": payload["title"],
            "source_title": lesson["title"],
            "goal": payload["goal"],
            "knowledge_path": f"knowledge/lessons/{lesson['id']}.json",
            "source_path": f"knowledge/sources/{lesson['id']}.md",
            "module_count": len(compact_modules),
            "modules": compact_modules,
            "practice": {
                "starts_after_lecture": True,
                "delivery": "one_at_a_time",
                "suggested_exercise_count": 4,
            },
        })

    first_lesson_id = lessons[0]["id"] if lessons else None
    course = {
        "schema_version": PROJECT_SCHEMA_VERSION,
        "title": title,
        "source_directory": str(
            course_dir.parent if course_dir.is_file() else course_dir
        ),
        "source_path": str(course_dir),
        "source_type": source_type,
        "lesson_count": len(lessons),
        "module_count": total_modules,
        "delivery": "lecture_then_practice",
        "construction": "independent_pedagogical_course",
    }
    curriculum = {
        "schema_version": PROJECT_SCHEMA_VERSION,
        "course_title": title,
        "lessons": curriculum_lessons,
    }
    progress_path = output_dir / "student" / "progress.json"
    if not progress_path.exists():
        atomic_write_json(progress_path, {
            "schema_version": PROJECT_SCHEMA_VERSION,
            "started_at": None,
            "current": {
                "lesson_id": first_lesson_id,
                "module_id": first_module_id,
                "step_index": 1 if first_module_id else None,
                "phase": "lecture",
                "exercise_index": None,
            },
            "completed_lessons": [],
            "completed_modules": [],
            "practice_progress": {},
            "concept_mastery": {},
            "durable_weaknesses": {},
            "teaching_preferences": {
                "mode": "lecture_then_practice",
                "pace": "normal",
                "lecture_style": "explain_first",
                "comprehension_checks_per_module": 1,
                "exercise_delivery": "one_at_a_time",
            },
            "history": [],
        })
    atomic_write_json(output_dir / "course.json", course)
    atomic_write_json(output_dir / "curriculum.json", curriculum)
    _atomic_write_text(output_dir / "AGENTS.md", _agents_instructions(title))
    _atomic_write_text(output_dir / "README.md", _project_readme(title))
    return {
        "output_dir": str(output_dir),
        "lessons": len(lessons),
        "modules": total_modules,
        "concepts": len(all_concepts),
    }


def _compile_video_course(
    course_dir: Path,
    *,
    output_dir: Path | None = None,
    work_dir: Path | None = None,
    course_hint: str | None = None,
    model: str = "small",
    model_dir: Path = Path(".models"),
    codex_executable: str = "codex",
    codex_retries: int = 2,
    runner: CommandRunner | None = None,
) -> dict[str, Any]:
    course_dir = course_dir.expanduser().resolve()
    if not course_dir.is_dir():
        raise CompileError(f"Course directory does not exist: {course_dir}")
    videos = discover_videos(course_dir)
    if not videos:
        raise CompileError(f"No supported videos found in: {course_dir}")
    output_dir = (
        output_dir.expanduser().resolve()
        if output_dir
        else course_dir / "tutor-project"
    )
    work_dir = (
        work_dir.expanduser().resolve()
        if work_dir
        else course_dir / ".course-compiler"
    )
    model_dir = model_dir.expanduser().resolve()
    if codex_retries < 0:
        raise CompileError("codex_retries must be non-negative")
    runner = runner or _default_runner

    manifest = _load_or_create_manifest(
        course_dir, videos, work_dir, output_dir, course_hint
    )
    for lesson in manifest["lessons"]:
        transcript = Path(lesson["transcript"])
        structure_dir = Path(lesson["structure"])
        assembled_dir = Path(lesson["assembled"])
        video = Path(lesson["source"]["path"])

        if not transcript.is_file():
            lesson["status"] = "transcribing"
            _save_manifest(work_dir, manifest)
            runner(
                _transcription_command(
                    video,
                    transcript,
                    model=model,
                    model_dir=model_dir,
                    audio_cache_dir=work_dir / "audio",
                    course_hint=course_hint,
                ),
                course_dir,
            )
            if not transcript.is_file():
                raise CompileError(f"Transcriber did not create: {transcript}")

        lesson["status"] = "structuring"
        _save_manifest(work_dir, manifest)
        prepare_workspace(transcript, structure_dir)
        process_structure_with_codex(
            structure_dir,
            runner=runner,
            codex_executable=codex_executable,
            retries=codex_retries,
        )
        assemble_workspace(structure_dir, assembled_dir)
        planning_dir = work_dir / "planning" / lesson["id"]
        lesson["plan"] = str(planning_dir / "plan.json")
        lesson["status"] = "planning"
        _save_manifest(work_dir, manifest)
        blocks = load_json(assembled_dir / "blocks.json")["blocks"]
        process_lesson_plan_with_codex(
            lesson,
            blocks,
            planning_dir,
            course_hint=course_hint,
            source_type="video",
            runner=runner,
            codex_executable=codex_executable,
            retries=codex_retries,
        )
        lesson["status"] = "complete"
        _save_manifest(work_dir, manifest)

    summary = package_tutor_project(
        course_dir,
        output_dir,
        manifest["lessons"],
        course_hint=course_hint,
    )
    manifest["status"] = "complete"
    _save_manifest(work_dir, manifest)
    return summary


def _load_or_create_book_manifest(
    book_path: Path,
    chapters: list[dict[str, Any]],
    work_dir: Path,
    output_dir: Path,
    course_hint: str | None,
) -> dict[str, Any]:
    manifest_path = work_dir / "compile-manifest.json"
    source_identity = {"type": "book", **_source_identity(book_path)}
    chapter_titles = [str(chapter["title"]) for chapter in chapters]
    if manifest_path.is_file():
        manifest = load_json(manifest_path)
        if (
            manifest.get("schema_version") != COMPILE_SCHEMA_VERSION
            or manifest.get("kind") != "book-compiler-run"
            or manifest.get("source") != source_identity
            or manifest.get("chapter_titles") != chapter_titles
            or manifest.get("course_hint") != course_hint
        ):
            raise CompileError(
                "The book or settings changed. Use another --work-dir for a new run."
            )
        manifest["output_dir"] = str(output_dir)
    else:
        lessons = []
        for index, chapter in enumerate(chapters, start=1):
            lesson_id = f"lesson-{index:03d}"
            lessons.append({
                "id": lesson_id,
                "title": str(chapter["title"]),
                "source": {
                    **source_identity,
                    "title": book_path.stem,
                    "chapter": str(chapter["title"]),
                    "chapter_index": index,
                },
                "status": "pending",
                "transcript": str(work_dir / "transcripts" / f"{lesson_id}.json"),
                "structure": str(work_dir / "structure" / lesson_id),
                "assembled": str(work_dir / "assembled" / lesson_id),
            })
        manifest = {
            "schema_version": COMPILE_SCHEMA_VERSION,
            "kind": "book-compiler-run",
            "created_at": utc_now(),
            "updated_at": utc_now(),
            "source": source_identity,
            "chapter_titles": chapter_titles,
            "output_dir": str(output_dir),
            "course_hint": course_hint,
            "lessons": lessons,
        }
        atomic_write_json(manifest_path, manifest)

    for lesson, chapter in zip(manifest["lessons"], chapters, strict=True):
        transcript = Path(lesson["transcript"])
        if not transcript.is_file():
            atomic_write_json(
                transcript,
                chapter_document(
                    book_path,
                    chapter,
                    int(lesson["source"]["chapter_index"]),
                ),
            )
    return manifest


def _compile_book(
    input_path: Path,
    book_path: Path,
    *,
    output_dir: Path | None,
    work_dir: Path | None,
    course_hint: str | None,
    codex_executable: str,
    codex_retries: int,
    runner: CommandRunner | None,
) -> dict[str, Any]:
    root = input_path if input_path.is_dir() else book_path.parent
    output_dir = (
        output_dir.expanduser().resolve()
        if output_dir
        else (
            root / "tutor-project"
            if input_path.is_dir()
            else root / f"{book_path.stem}-tutor"
        )
    )
    work_dir = (
        work_dir.expanduser().resolve()
        if work_dir
        else (
            root / ".course-compiler"
            if input_path.is_dir()
            else root / f".course-compiler-{book_path.stem}"
        )
    )
    if codex_retries < 0:
        raise CompileError("codex_retries must be non-negative")
    try:
        chapters = extract_book(book_path)
    except (BookError, OSError, UnicodeError) as error:
        raise CompileError(str(error)) from error
    runner = runner or _default_runner
    manifest = _load_or_create_book_manifest(
        book_path, chapters, work_dir, output_dir, course_hint
    )

    for lesson in manifest["lessons"]:
        structure_dir = Path(lesson["structure"])
        assembled_dir = Path(lesson["assembled"])
        lesson["status"] = "structuring"
        _save_manifest(work_dir, manifest)
        prepare_workspace(
            Path(lesson["transcript"]),
            structure_dir,
            unit_seconds=80.0,
            context_seconds=2.0,
        )
        process_structure_with_codex(
            structure_dir,
            runner=runner,
            codex_executable=codex_executable,
            retries=codex_retries,
        )
        assemble_workspace(structure_dir, assembled_dir)
        planning_dir = work_dir / "planning" / lesson["id"]
        lesson["plan"] = str(planning_dir / "plan.json")
        lesson["status"] = "planning"
        _save_manifest(work_dir, manifest)
        blocks = load_json(assembled_dir / "blocks.json")["blocks"]
        process_lesson_plan_with_codex(
            lesson,
            blocks,
            planning_dir,
            course_hint=course_hint,
            source_type="book",
            runner=runner,
            codex_executable=codex_executable,
            retries=codex_retries,
        )
        lesson["status"] = "complete"
        _save_manifest(work_dir, manifest)

    summary = package_tutor_project(
        book_path,
        output_dir,
        manifest["lessons"],
        course_hint=course_hint,
    )
    manifest["status"] = "complete"
    _save_manifest(work_dir, manifest)
    return summary


def compile_course(
    course_dir: Path,
    *,
    output_dir: Path | None = None,
    work_dir: Path | None = None,
    course_hint: str | None = None,
    model: str = "small",
    model_dir: Path = Path(".models"),
    codex_executable: str = "codex",
    codex_retries: int = 2,
    runner: CommandRunner | None = None,
) -> dict[str, Any]:
    input_path = course_dir.expanduser().resolve()
    if not input_path.exists():
        raise CompileError(f"Course source does not exist: {input_path}")

    if input_path.is_file():
        if input_path.suffix.casefold() not in BOOK_EXTENSIONS:
            raise CompileError(f"Unsupported book file: {input_path}")
        return _compile_book(
            input_path,
            input_path,
            output_dir=output_dir,
            work_dir=work_dir,
            course_hint=course_hint,
            codex_executable=codex_executable,
            codex_retries=codex_retries,
            runner=runner,
        )

    videos = discover_videos(input_path)
    books = discover_books(input_path)
    if videos and books:
        raise CompileError(
            "Mixed input is not allowed: the folder contains both videos and books. "
            "Put them in separate folders; nothing was started."
        )
    if len(books) > 1:
        raise CompileError(
            "A book tutor accepts exactly one book per project; "
            f"found {len(books)} supported book files."
        )
    if books:
        return _compile_book(
            input_path,
            books[0],
            output_dir=output_dir,
            work_dir=work_dir,
            course_hint=course_hint,
            codex_executable=codex_executable,
            codex_retries=codex_retries,
            runner=runner,
        )
    if videos:
        return _compile_video_course(
            input_path,
            output_dir=output_dir,
            work_dir=work_dir,
            course_hint=course_hint,
            model=model,
            model_dir=model_dir,
            codex_executable=codex_executable,
            codex_retries=codex_retries,
            runner=runner,
        )
    raise CompileError(f"No supported videos or books found in: {input_path}")
