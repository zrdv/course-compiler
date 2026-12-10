from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from course_compiler.compiler import CompileError, compile_course

from course_compiler.structure import (
    StructureError,
    assemble_workspace,
    next_unit,
    prepare_workspace,
    validate_workspace,
    workspace_status,
)

from course_compiler.transcription import (
    SAMPLE_RATE,
    ChunkPlan,
    ResumeMismatchError,
    TranscriptionSettings,
    atomic_write_npy,
    atomic_write_json,
    audio_cache_path,
    build_document,
    checkpoint_path,
    completed_chunk_indices,
    format_timestamp,
    load_json,
    plan_chunks,
    segments_for_chunk,
    source_fingerprint,
    utc_now,
    validate_resume,
)

DEFAULT_PROMPT = (
    "Учебная лекция. Точно сохраняй специальные термины, имена, числа, "
    "формулы и английские идентификаторы."
)


def positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def non_negative_float(value: str) -> float:
    parsed = float(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="course")
    subparsers = parser.add_subparsers(dest="command", required=True)

    doctor = subparsers.add_parser("doctor", help="Check local dependencies")
    doctor.add_argument("--video", type=Path, help="Optionally verify a media file")
    doctor.set_defaults(handler=run_doctor)

    transcribe = subparsers.add_parser(
        "transcribe", help="Create a resumable timestamped transcript"
    )
    transcribe.add_argument("video", type=Path)
    transcribe.add_argument("--output", type=Path)
    transcribe.add_argument("--model", default="small")
    transcribe.add_argument("--model-dir", type=Path, default=Path(".models"))
    transcribe.add_argument(
        "--audio-cache-dir", type=Path, default=Path(".cache/audio")
    )
    transcribe.add_argument("--no-audio-cache", action="store_true")
    transcribe.add_argument("--language", default="ru")
    transcribe.add_argument("--device", default="cpu")
    transcribe.add_argument("--compute-type", default="int8")
    transcribe.add_argument("--cpu-threads", type=int, default=6)
    transcribe.add_argument("--beam-size", type=int, default=1)
    transcribe.add_argument("--temperature", type=non_negative_float, default=0.0)
    transcribe.add_argument("--internal-chunk-seconds", type=int, default=15)
    transcribe.add_argument("--max-new-tokens", type=int, default=128)
    transcribe.add_argument("--repetition-penalty", type=float, default=1.1)
    transcribe.add_argument("--no-repeat-ngram-size", type=int, default=3)
    transcribe.add_argument("--chunk-seconds", type=positive_float, default=900.0)
    transcribe.add_argument("--overlap-seconds", type=non_negative_float, default=5.0)
    transcribe.add_argument("--start-seconds", type=non_negative_float, default=0.0)
    transcribe.add_argument("--limit-seconds", type=positive_float)
    transcribe.add_argument("--initial-prompt", default=DEFAULT_PROMPT)
    transcribe.add_argument("--word-timestamps", action="store_true")
    transcribe.add_argument("--no-vad", action="store_true")
    transcribe.add_argument("--allow-model-download", action="store_true")
    transcribe.add_argument("--force", action="store_true")
    transcribe.set_defaults(handler=run_transcribe)

    compile_command = subparsers.add_parser(
        "compile",
        help=(
            "Compile a video folder, one-book folder, or book file into a tutor"
        ),
    )
    compile_command.add_argument(
        "course_dir",
        type=Path,
        metavar="SOURCE",
        help="Video directory, one-book directory, or supported book file",
    )
    compile_command.add_argument("--output", type=Path)
    compile_command.add_argument("--work-dir", type=Path)
    compile_command.add_argument("--course-hint")
    compile_command.add_argument("--model", default="small")
    compile_command.add_argument("--model-dir", type=Path, default=Path(".models"))
    compile_command.add_argument("--codex-command", default="codex")
    compile_command.add_argument("--codex-retries", type=int, default=2)
    compile_command.set_defaults(handler=run_compile)

    structure = subparsers.add_parser(
        "structure", help="Turn a transcript into validated semantic units"
    )
    structure_commands = structure.add_subparsers(dest="structure_command", required=True)

    prepare = structure_commands.add_parser("prepare", help="Prepare the semantic work queue")
    prepare.add_argument("transcript", type=Path)
    prepare.add_argument("--work-dir", type=Path)
    prepare.add_argument("--unit-seconds", type=positive_float, default=600.0)
    prepare.add_argument("--context-seconds", type=non_negative_float, default=30.0)
    prepare.set_defaults(handler=run_structure_prepare)

    status = structure_commands.add_parser("status", help="Show semantic work progress")
    status.add_argument("work_dir", type=Path)
    status.add_argument("--json", action="store_true")
    status.set_defaults(handler=run_structure_status)

    next_command = structure_commands.add_parser("next", help="Show the next unit to process")
    next_command.add_argument("work_dir", type=Path)
    next_command.set_defaults(handler=run_structure_next)

    validate = structure_commands.add_parser("validate", help="Validate every semantic result")
    validate.add_argument("work_dir", type=Path)
    validate.add_argument("--json", action="store_true")
    validate.set_defaults(handler=run_structure_validate)

    assemble = structure_commands.add_parser("assemble", help="Assemble validated lesson sources")
    assemble.add_argument("work_dir", type=Path)
    assemble.add_argument("--output", type=Path, required=True)
    assemble.set_defaults(handler=run_structure_assemble)
    return parser


def run_compile(args: argparse.Namespace) -> int:
    summary = compile_course(
        args.course_dir,
        output_dir=args.output,
        work_dir=args.work_dir,
        course_hint=args.course_hint,
        model=args.model,
        model_dir=args.model_dir,
        codex_executable=args.codex_command,
        codex_retries=args.codex_retries,
    )
    print(
        f"Complete: {summary['lessons']} lessons, "
        f"{summary['modules']} teaching modules -> {summary['output_dir']}"
    )
    print("Open that directory in Codex and say: Начнём")
    return 0


def run_structure_prepare(args: argparse.Namespace) -> int:
    transcript = args.transcript.expanduser().resolve()
    work_dir = (
        args.work_dir.expanduser().resolve()
        if args.work_dir
        else (Path.cwd() / "work" / transcript.stem).resolve()
    )
    manifest = prepare_workspace(
        transcript,
        work_dir,
        unit_seconds=args.unit_seconds,
        context_seconds=args.context_seconds,
    )
    print(f"Prepared {len(manifest['units'])} units: {work_dir}")
    print(f"Instructions: {work_dir / 'INSTRUCTIONS.md'}")
    print(f"Next: course structure next {work_dir}")
    return 0


def _print_structure_status(status: dict) -> None:
    totals = status["totals"]
    print(
        f"Complete: {totals['complete']}; pending: {totals['pending']}; "
        f"invalid: {totals['invalid']}"
    )
    for unit in status["units"]:
        print(f"{unit['unit_id']}: {unit['status']}")
        for issue in unit["issues"]:
            print(f"  - {issue}")


def run_structure_status(args: argparse.Namespace) -> int:
    status = workspace_status(args.work_dir)
    if args.json:
        print(json.dumps(status, ensure_ascii=False, indent=2))
    else:
        _print_structure_status(status)
    return 0


def run_structure_next(args: argparse.Namespace) -> int:
    unit = next_unit(args.work_dir)
    if unit is None:
        print("All units are complete and valid.")
        return 0
    print(f"Status: {unit['status']}")
    print(f"Unit: {unit['unit_path']}")
    print(f"Result: {unit['result_path']}")
    print(f"Instructions: {unit['instructions_path']}")
    print(f"Schema: {unit['schema_path']}")
    for issue in unit["issues"]:
        print(f"Issue: {issue}")
    return 0


def run_structure_validate(args: argparse.Namespace) -> int:
    validation = validate_workspace(args.work_dir)
    if args.json:
        print(json.dumps(validation, ensure_ascii=False, indent=2))
    else:
        _print_structure_status(validation)
        for issue in validation["global_issues"]:
            print(f"Global issue: {issue}")
        print("VALID" if validation["valid"] else "NOT VALID")
    return 0 if validation["valid"] else 1


def run_structure_assemble(args: argparse.Namespace) -> int:
    result = assemble_workspace(args.work_dir, args.output)
    print(
        f"Assembled {result['blocks']} blocks, {result['uncertainties']} uncertainties -> {result['output_dir']}"
    )
    return 0


def run_doctor(args: argparse.Namespace) -> int:
    print(f"Python: {sys.version.split()[0]}")
    whisper_spec = importlib.util.find_spec("faster_whisper")
    if whisper_spec is None:
        print("faster-whisper: MISSING")
        return 1

    import av
    import ctranslate2
    import faster_whisper

    print(f"faster-whisper: {faster_whisper.__version__}")
    print(f"CTranslate2: {ctranslate2.__version__}")
    print(f"PyAV: {av.__version__}")
    print(f"CPU compute types: {sorted(ctranslate2.get_supported_compute_types('cpu'))}")
    ffmpeg = shutil.which("ffmpeg")
    print(f"FFmpeg CLI: {ffmpeg or 'not installed (optional for transcription)'}")

    if args.video:
        path = args.video.expanduser().resolve()
        if not path.is_file():
            print(f"Video: MISSING ({path})")
            return 1
        with av.open(str(path)) as container:
            duration = float(container.duration / av.time_base) if container.duration else 0
            audio_streams = len(container.streams.audio)
        print(f"Video: {path}")
        print(f"Size: {path.stat().st_size} bytes")
        print(f"Duration: {format_timestamp(duration)}")
        print(f"Audio streams: {audio_streams}")
        if audio_streams == 0:
            return 1
    return 0


def _chunk_payload(
    plan: ChunkPlan,
    elapsed_seconds: float,
    segments: list[dict],
) -> dict:
    return {
        "index": plan.index,
        "status": "completed",
        "core_start": round(plan.core_start, 3),
        "core_end": round(plan.core_end, 3),
        "context_start": round(plan.context_start, 3),
        "context_end": round(plan.context_end, 3),
        "elapsed_seconds": round(elapsed_seconds, 3),
        "segments": segments,
    }


def run_transcribe(args: argparse.Namespace) -> int:
    from faster_whisper import WhisperModel, __version__ as engine_version
    from faster_whisper.audio import decode_audio

    video = args.video.expanduser().resolve()
    if not video.is_file():
        print(f"Video does not exist: {video}", file=sys.stderr)
        return 2
    if args.cpu_threads <= 0:
        print("--cpu-threads must be positive", file=sys.stderr)
        return 2
    if args.beam_size <= 0:
        print("--beam-size must be positive", file=sys.stderr)
        return 2
    if args.temperature > 1:
        print("--temperature must be between zero and one", file=sys.stderr)
        return 2
    if args.internal_chunk_seconds <= 0 or args.max_new_tokens <= 0:
        print("internal chunk size and max tokens must be positive", file=sys.stderr)
        return 2
    if args.repetition_penalty < 1:
        print("--repetition-penalty must be at least one", file=sys.stderr)
        return 2
    if args.no_repeat_ngram_size < 0:
        print("--no-repeat-ngram-size must be non-negative", file=sys.stderr)
        return 2

    output = (
        args.output.expanduser().resolve()
        if args.output
        else (Path.cwd() / "transcripts" / f"{video.stem}.json").resolve()
    )
    partial = checkpoint_path(output)
    if output.exists() and not args.force:
        print(f"Transcript already exists: {output}", file=sys.stderr)
        print("Use --force to replace it.", file=sys.stderr)
        return 2

    source = source_fingerprint(video)
    cache = audio_cache_path(args.audio_cache_dir.expanduser().resolve(), source)
    decode_started = time.monotonic()
    if cache.exists() and not args.no_audio_cache:
        print(f"Loading cached audio: {cache}", flush=True)
        audio = np.load(cache, mmap_mode="r", allow_pickle=False)
        operation = "Loaded"
    else:
        print(f"Decoding audio: {video}", flush=True)
        decoded = decode_audio(str(video), sampling_rate=SAMPLE_RATE)
        if args.no_audio_cache:
            audio = decoded
        else:
            print(f"Caching decoded audio: {cache}", flush=True)
            atomic_write_npy(cache, decoded)
            audio = np.load(cache, mmap_mode="r", allow_pickle=False)
        operation = "Decoded"
    media_duration = len(audio) / SAMPLE_RATE
    print(
        f"{operation} {format_timestamp(media_duration)} in "
        f"{time.monotonic() - decode_started:.1f}s",
        flush=True,
    )

    range_start = args.start_seconds
    if range_start >= media_duration:
        print("--start-seconds is outside the media", file=sys.stderr)
        return 2
    range_end = media_duration
    if args.limit_seconds is not None:
        range_end = min(media_duration, range_start + args.limit_seconds)

    settings = TranscriptionSettings(
        model=args.model,
        language=args.language,
        device=args.device,
        compute_type=args.compute_type,
        cpu_threads=args.cpu_threads,
        beam_size=args.beam_size,
        temperature=args.temperature,
        internal_chunk_seconds=args.internal_chunk_seconds,
        max_new_tokens=args.max_new_tokens,
        repetition_penalty=args.repetition_penalty,
        no_repeat_ngram_size=args.no_repeat_ngram_size,
        vad_filter=not args.no_vad,
        word_timestamps=args.word_timestamps,
        chunk_seconds=args.chunk_seconds,
        overlap_seconds=args.overlap_seconds,
        range_start=range_start,
        range_end=range_end,
        initial_prompt=args.initial_prompt,
    )
    try:
        plans = plan_chunks(
            range_start,
            range_end,
            args.chunk_seconds,
            args.overlap_seconds,
        )
    except ValueError as error:
        print(str(error), file=sys.stderr)
        return 2

    created_at = utc_now()
    completed_chunks: list[dict] = []
    if partial.exists() and not args.force:
        checkpoint = load_json(partial)
        try:
            validate_resume(checkpoint, source, settings)
        except ResumeMismatchError as error:
            print(f"Cannot resume: {error}", file=sys.stderr)
            print("Use --force to start again.", file=sys.stderr)
            return 2
        created_at = checkpoint["created_at"]
        segments_by_chunk: dict[int, list[dict]] = {}
        for segment in checkpoint.get("segments", []):
            segments_by_chunk.setdefault(int(segment["chunk_index"]), []).append(segment)
        for chunk in checkpoint.get("chunks", []):
            restored = dict(chunk)
            restored["segments"] = segments_by_chunk.get(int(chunk["index"]), [])
            completed_chunks.append(restored)
        done = completed_chunk_indices(checkpoint)
        print(f"Resuming checkpoint: {len(done)}/{len(plans)} chunks complete", flush=True)
    else:
        done = set()

    print(
        f"Loading model {args.model!r} on {args.device}/{args.compute_type}",
        flush=True,
    )
    model = WhisperModel(
        args.model,
        device=args.device,
        compute_type=args.compute_type,
        cpu_threads=args.cpu_threads,
        download_root=str(args.model_dir.expanduser().resolve()),
        local_files_only=not args.allow_model_download,
    )

    for plan in plans:
        if plan.index in done:
            continue
        print(
            f"[{plan.index + 1}/{len(plans)}] "
            f"{format_timestamp(plan.core_start)}–{format_timestamp(plan.core_end)}",
            flush=True,
        )
        started = time.monotonic()
        sample_start = round(plan.context_start * SAMPLE_RATE)
        sample_end = round(plan.context_end * SAMPLE_RATE)
        chunk_audio = audio[sample_start:sample_end]
        raw_segments, _ = model.transcribe(
            chunk_audio,
            language=args.language,
            beam_size=args.beam_size,
            temperature=args.temperature,
            chunk_length=args.internal_chunk_seconds,
            max_new_tokens=args.max_new_tokens,
            repetition_penalty=args.repetition_penalty,
            no_repeat_ngram_size=args.no_repeat_ngram_size,
            vad_filter=not args.no_vad,
            initial_prompt=args.initial_prompt,
            word_timestamps=args.word_timestamps,
            condition_on_previous_text=True,
        )
        accepted = segments_for_chunk(
            raw_segments,
            plan,
            is_last=plan.index == len(plans) - 1,
        )
        elapsed = time.monotonic() - started
        completed_chunks.append(_chunk_payload(plan, elapsed, accepted))
        document = build_document(
            status="in_progress",
            source=source,
            settings=settings,
            media_duration=media_duration,
            chunks=completed_chunks,
            created_at=created_at,
            engine_version=engine_version,
        )
        atomic_write_json(partial, document)
        print(
            f"Saved {len(accepted)} segments in {elapsed:.1f}s -> {partial}",
            flush=True,
        )

    final_document = build_document(
        status="complete",
        source=source,
        settings=settings,
        media_duration=media_duration,
        chunks=completed_chunks,
        created_at=created_at,
        engine_version=engine_version,
    )
    atomic_write_json(output, final_document)
    if partial.exists():
        partial.unlink()
    print(f"Complete: {len(final_document['segments'])} segments -> {output}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = args.handler(args)
    except CompileError as error:
        print(f"Compile error: {error}", file=sys.stderr)
        result = 2
    except StructureError as error:
        print(f"Structure error: {error}", file=sys.stderr)
        result = 2
    except KeyboardInterrupt:
        print("\nInterrupted; completed chunks remain in the checkpoint.", file=sys.stderr)
        result = 130
    raise SystemExit(result)
