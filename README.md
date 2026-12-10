# Course Compiler

Turn a video course or a book into a personal AI tutor you can open in Codex.
The source sets the subject and depth. The tutor teaches it in a new order,
with short explanations, comprehension checks, and practice at the end of each
lesson. Progress lives in a file, so a new conversation can pick up where you
left off.

## What it does

| Stage | What happens |
| --- | --- |
| Extract | `faster-whisper` transcribes video audio locally with timestamps. For a book, Python extracts text and source locations. |
| Structure | The Python CLI splits the material into bounded chunks. Codex produces semantic blocks, and the CLI validates the output and checks that every source segment is accounted for. |
| Plan | A separate Codex pass builds the teaching plan for each lesson. It can reorder topics, drop tangents and repetition, and split explanations into small steps. |
| Package | The CLI writes a tutor workspace with `AGENTS.md`, `curriculum.json`, lesson files, source references, and `student/progress.json`. |

During study, the tutor explains one step at a time, pauses for follow-up
questions, and checks understanding after each module. It gives practice
exercises one at a time after the lesson's explanations. Its instructions also
tell it to record recurring difficulties and learning preferences in the
progress file.

## Try it with a short lesson

Requires Python 3.12+ and a signed-in Codex CLI available as `codex`. Commands
below are for Linux or WSL and start from the repository root.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e .
codex --version
.venv/bin/python -m course_compiler compile examples/priority-queues.md \
  --course-hint "Introduction to priority queues and binary heaps"
```

Open `examples/priority-queues-tutor/` as a project in Codex and say
**“Let's start.”** The demo uses an original, short Markdown lesson and
requires Codex for planning.

## Use your own course

For video, put the lessons in one folder and use numeric prefixes to set their
order. Download the default Whisper model once, then compile the folder:

```bash
.venv/bin/python -c 'from faster_whisper.utils import download_model; download_model("small", cache_dir=".models")'
.venv/bin/python -m course_compiler compile /path/to/lessons \
  --course-hint "Advanced Go"
```

The tutor appears in `/path/to/lessons/tutor-project/`. Audio decoding uses
PyAV. The default transcription configuration is Russian, CPU, and INT8.
Transcription runs locally. The semantic and planning stages send extracted
text to Codex.

For books, pass a supported file directly or put one book in a folder.
Supported formats are Markdown, plain text, EPUB, DOCX, and PDF with an
extractable text layer. Each project takes either a folder of videos or one
book. Video frames and screenshots are outside the extraction pipeline.

If compilation is interrupted, rerun the same command to reuse completed
transcripts, validated semantic chunks, and plans. Use a fresh `--output`
directory when trying a different curriculum alongside a tutor you already use.

## Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
```

The compiler tests use a fake command runner. They exercise video and book
packaging, resuming from cached work, and plan validation with synthetic inputs.
