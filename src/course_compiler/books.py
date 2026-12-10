from __future__ import annotations

import html
import re
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from xml.etree import ElementTree


BOOK_EXTENSIONS = {".pdf", ".epub", ".md", ".markdown", ".txt", ".docx"}
MAX_FRAGMENT_CHARS = 3_000
PDF_PAGES_PER_CHAPTER = 15


class BookError(RuntimeError):
    pass


class _HTMLTextExtractor(HTMLParser):
    BLOCK_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "pre", "blockquote"}

    def __init__(self) -> None:
        super().__init__()
        self.blocks: list[tuple[str, str]] = []
        self._tag: str | None = None
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self.BLOCK_TAGS:
            self._flush()
            self._tag = tag

    def handle_endtag(self, tag: str) -> None:
        if self._tag == tag:
            self._flush()

    def handle_data(self, data: str) -> None:
        if self._tag:
            self._parts.append(data)

    def _flush(self) -> None:
        text = _clean_text(" ".join(self._parts))
        if text and self._tag:
            kind = "heading" if self._tag.startswith("h") else "paragraph"
            self.blocks.append((kind, text))
        self._tag = None
        self._parts = []


def _clean_text(value: str) -> str:
    value = html.unescape(value).replace("\u00a0", " ")
    value = re.sub(r"[ \t]+", " ", value)
    value = re.sub(r"\n{3,}", "\n\n", value)
    return value.strip()


def _split_long(value: str) -> list[str]:
    value = _clean_text(value)
    if len(value) <= MAX_FRAGMENT_CHARS:
        return [value] if value else []
    sentences = re.split(r"(?<=[.!?])\s+", value)
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        if current and len(current) + len(sentence) + 1 > MAX_FRAGMENT_CHARS:
            chunks.append(current)
            current = ""
        if len(sentence) > MAX_FRAGMENT_CHARS:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(
                sentence[index:index + MAX_FRAGMENT_CHARS]
                for index in range(0, len(sentence), MAX_FRAGMENT_CHARS)
            )
        else:
            current = f"{current} {sentence}".strip()
    if current:
        chunks.append(current)
    return chunks


def _make_chapters(
    title: str,
    blocks: list[tuple[str, str, int | None]],
) -> list[dict[str, Any]]:
    chapters: list[dict[str, Any]] = []
    current: dict[str, Any] = {"title": title, "fragments": []}
    paragraph = 0
    for kind, text, page in blocks:
        if kind == "heading" and current["fragments"]:
            chapters.append(current)
            current = {"title": text, "fragments": []}
            paragraph = 0
            continue
        if kind == "heading" and not current["fragments"]:
            current["title"] = text
            continue
        for part in _split_long(text):
            paragraph += 1
            current["fragments"].append({
                "text": part,
                "kind": kind,
                "page": page,
                "paragraph": paragraph,
            })
    if current["fragments"]:
        chapters.append(current)
    if not chapters:
        raise BookError("The book contains no extractable text")
    return chapters


def _extract_text_book(path: Path) -> list[dict[str, Any]]:
    raw = path.read_text(encoding="utf-8-sig")
    blocks: list[tuple[str, str, int | None]] = []
    if path.suffix.casefold() in {".md", ".markdown"}:
        in_code = False
        code: list[str] = []
        paragraph: list[str] = []

        def flush_paragraph() -> None:
            if paragraph:
                blocks.append(("paragraph", "\n".join(paragraph), None))
                paragraph.clear()

        for line in raw.splitlines():
            if line.strip().startswith("```"):
                if in_code:
                    blocks.append(("code", "\n".join(code), None))
                    code.clear()
                    in_code = False
                else:
                    flush_paragraph()
                    in_code = True
                continue
            if in_code:
                code.append(line)
                continue
            heading = re.match(r"^\s*#{1,6}\s+(.+?)\s*#*\s*$", line)
            if heading:
                flush_paragraph()
                blocks.append(("heading", heading.group(1), None))
            elif line.strip():
                paragraph.append(line.strip())
            else:
                flush_paragraph()
        flush_paragraph()
        if code:
            blocks.append(("code", "\n".join(code), None))
    else:
        pages = raw.split("\f")
        for page_index, page_text in enumerate(pages, start=1):
            for paragraph in re.split(r"\n\s*\n", page_text):
                if _clean_text(paragraph):
                    page = page_index if len(pages) > 1 else None
                    blocks.append(("paragraph", paragraph, page))
    return _make_chapters(path.stem, blocks)


def _extract_epub(path: Path) -> list[dict[str, Any]]:
    with zipfile.ZipFile(path) as archive:
        try:
            container = ElementTree.fromstring(archive.read("META-INF/container.xml"))
            rootfile = next(
                node.attrib["full-path"]
                for node in container.iter()
                if node.tag.endswith("rootfile")
            )
            opf = ElementTree.fromstring(archive.read(rootfile))
        except (KeyError, StopIteration, ElementTree.ParseError) as error:
            raise BookError(f"Invalid EPUB container: {path}") from error
        base = Path(rootfile).parent
        manifest = {
            node.attrib.get("id"): node.attrib.get("href")
            for node in opf.iter()
            if node.tag.endswith("item")
        }
        spine = [
            node.attrib.get("idref")
            for node in opf.iter()
            if node.tag.endswith("itemref")
        ]
        chapters: list[dict[str, Any]] = []
        for item_id in spine:
            href = manifest.get(item_id)
            if not href:
                continue
            member = (base / href).as_posix()
            parser = _HTMLTextExtractor()
            try:
                parser.feed(archive.read(member).decode("utf-8", errors="replace"))
            except KeyError as error:
                raise BookError(f"EPUB spine entry is missing: {member}") from error
            blocks = [(kind, text, None) for kind, text in parser.blocks]
            if not blocks:
                continue
            chapters.extend(_make_chapters(Path(href).stem, blocks))
    if not chapters:
        raise BookError("The EPUB contains no extractable text")
    return chapters


def _extract_pdf(path: Path) -> list[dict[str, Any]]:
    try:
        from pypdf import PdfReader
    except ImportError as error:
        raise BookError(
            "PDF support requires pypdf; reinstall Course Compiler dependencies"
        ) from error
    try:
        reader = PdfReader(str(path))
    except Exception as error:
        raise BookError(f"Cannot read PDF: {path}") from error
    chapters: list[dict[str, Any]] = []
    for start in range(0, len(reader.pages), PDF_PAGES_PER_CHAPTER):
        fragments: list[dict[str, Any]] = []
        paragraph_number = 0
        end = min(len(reader.pages), start + PDF_PAGES_PER_CHAPTER)
        for page_index in range(start, end):
            text = reader.pages[page_index].extract_text() or ""
            for paragraph in re.split(r"\n\s*\n|(?<!\n)\n(?=[A-ZА-ЯЁ])", text):
                for part in _split_long(paragraph):
                    paragraph_number += 1
                    fragments.append({
                        "text": part,
                        "kind": "paragraph",
                        "page": page_index + 1,
                        "paragraph": paragraph_number,
                    })
        if fragments:
            label = (
                f"Pages {start + 1}–{end}"
                if end > start + 1
                else f"Page {start + 1}"
            )
            chapters.append({"title": label, "fragments": fragments})
    if not chapters:
        raise BookError(
            "The PDF contains no extractable text. Scanned PDFs require OCR, "
            "which is not supported yet."
        )
    return chapters


def _extract_docx(path: Path) -> list[dict[str, Any]]:
    with zipfile.ZipFile(path) as archive:
        try:
            root = ElementTree.fromstring(archive.read("word/document.xml"))
        except (KeyError, ElementTree.ParseError) as error:
            raise BookError(f"Invalid DOCX document: {path}") from error
    namespace = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    blocks: list[tuple[str, str, int | None]] = []
    for paragraph in root.iter(f"{namespace}p"):
        text = "".join(
            node.text or "" for node in paragraph.iter(f"{namespace}t")
        )
        if not _clean_text(text):
            continue
        style_node = paragraph.find(f"{namespace}pPr/{namespace}pStyle")
        style = (
            style_node.attrib.get(f"{namespace}val", "")
            if style_node is not None
            else ""
        )
        kind = "heading" if style.casefold().startswith("heading") else "paragraph"
        blocks.append((kind, text, None))
    return _make_chapters(path.stem, blocks)


def extract_book(path: Path) -> list[dict[str, Any]]:
    path = path.expanduser().resolve()
    suffix = path.suffix.casefold()
    if suffix not in BOOK_EXTENSIONS:
        raise BookError(f"Unsupported book format: {suffix or '(none)'}")
    if suffix in {".txt", ".md", ".markdown"}:
        return _extract_text_book(path)
    if suffix == ".epub":
        return _extract_epub(path)
    if suffix == ".pdf":
        return _extract_pdf(path)
    return _extract_docx(path)


def chapter_document(
    book_path: Path,
    chapter: dict[str, Any],
    chapter_index: int,
) -> dict[str, Any]:
    chapter_title = str(chapter["title"])
    segments = []
    for index, fragment in enumerate(chapter["fragments"], start=1):
        locator: dict[str, Any] = {
            "type": "book",
            "chapter": chapter_title,
            "paragraph": fragment["paragraph"],
            "citation": f"{chapter_title}, paragraph {fragment['paragraph']}",
        }
        if fragment.get("page") is not None:
            locator["page"] = fragment["page"]
            locator["citation"] = (
                f"{chapter_title}, page {fragment['page']}, "
                f"paragraph {fragment['paragraph']}"
            )
        segments.append({
            "id": f"seg-{index:06d}",
            "start": float(index - 1),
            "end": float(index),
            "text": fragment["text"],
            "kind": fragment["kind"],
            "locator": locator,
        })
    return {
        "schema_version": 1,
        "status": "complete",
        "source": {
            "type": "book",
            "path": str(book_path),
            "filename": book_path.name,
            "title": book_path.stem,
            "chapter": chapter_title,
            "chapter_index": chapter_index,
        },
        "segments": segments,
    }

