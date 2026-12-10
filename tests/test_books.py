from __future__ import annotations

import tempfile
import unittest
import zipfile
from pathlib import Path

from course_compiler.books import extract_book


class BookExtractorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_extracts_epub_spine_and_headings(self) -> None:
        book = self.root / "workers.epub"
        with zipfile.ZipFile(book, "w") as archive:
            archive.writestr(
                "META-INF/container.xml",
                """<?xml version="1.0"?>
                <container xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
                  <rootfiles>
                    <rootfile full-path="OPS/content.opf"/>
                  </rootfiles>
                </container>""",
            )
            archive.writestr(
                "OPS/content.opf",
                """<?xml version="1.0"?>
                <package xmlns="http://www.idpf.org/2007/opf">
                  <manifest>
                    <item id="chapter" href="chapter.xhtml"
                          media-type="application/xhtml+xml"/>
                  </manifest>
                  <spine><itemref idref="chapter"/></spine>
                </package>""",
            )
            archive.writestr(
                "OPS/chapter.xhtml",
                "<html><body><h1>Workers</h1>"
                "<p>Start <em>tasks</em> concurrently.</p></body></html>",
            )

        chapters = extract_book(book)

        self.assertEqual([chapter["title"] for chapter in chapters], ["Workers"])
        self.assertEqual(
            chapters[0]["fragments"][0]["text"],
            "Start tasks concurrently.",
        )

    def test_extracts_docx_heading_as_chapter(self) -> None:
        book = self.root / "channels.docx"
        document = """<?xml version="1.0"?>
        <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
          <w:body>
            <w:p>
              <w:pPr><w:pStyle w:val="Heading1"/></w:pPr>
              <w:r><w:t>Channels</w:t></w:r>
            </w:p>
            <w:p><w:r><w:t>Channels coordinate workers.</w:t></w:r></w:p>
          </w:body>
        </w:document>"""
        with zipfile.ZipFile(book, "w") as archive:
            archive.writestr("word/document.xml", document)

        chapters = extract_book(book)

        self.assertEqual([chapter["title"] for chapter in chapters], ["Channels"])
        self.assertEqual(
            chapters[0]["fragments"][0]["text"],
            "Channels coordinate workers.",
        )


if __name__ == "__main__":
    unittest.main()

