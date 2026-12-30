"""Dedicated citation maintenance tests; no live model or warehouse required."""
from io import BytesIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ai import citation_metadata as citation


class CitationMetadata(unittest.TestCase):
    def test_version_and_exact_metadata(self):
        archive = citation.current_citation()
        self.assertIsNotNone(archive)
        self.assertEqual(archive.version, "1.4.1")
        self.assertEqual(archive.author, "Kolade Oluwatoyin Folami")
        self.assertEqual(archive.date, "2026-12-29")
        self.assertEqual(archive.orcid, "0009-0007-2305-3390")
        self.assertEqual(archive.doi, "10.5281/zenodo.25771459")
        self.assertEqual(archive.license, "CC BY 4.0")
        self.assertEqual(archive.url, "https://doi.org/10.5281/zenodo.25771459")
        self.assertEqual(archive.title, "EpiCounty: County-Level Public Health Research and Analytics Platform - Version 1.4.1 Documentation Archive")

    def test_four_formats(self):
        archive = citation.current_citation()
        formats = archive.formats()
        self.assertEqual(list(formats), ["APA", "Vancouver", "Chicago", "BibTeX"])
        for style, rendered in formats.items():
            with self.subTest(style=style):
                self.assertIn(archive.title, rendered)
                self.assertIn(archive.url, rendered)
                self.assertIn("2026", rendered)
        self.assertTrue(formats["APA"].startswith("Folami, K. O. (2026)."))
        self.assertTrue(formats["Vancouver"].startswith("Folami KO."))
        self.assertTrue(formats["Chicago"].startswith("Folami, Kolade Oluwatoyin."))
        self.assertIn("doi = {10.5281/zenodo.25771459}", formats["BibTeX"])
        self.assertIn("version = {1.4.1}", formats["BibTeX"])

    def test_unknown_version_never_reuses_doi(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "VERSION").write_text("9.9.9\n", encoding="utf-8")
            with patch.object(citation, "PROJECT_ROOT", root):
                self.assertIsNone(citation.current_citation())
                self.assertEqual(citation.documentation_citation_markdown(), "")

    def test_repository_citation_metadata(self):
        # The CFF is a fixed, version-bound repository document. Verify its
        # complete canonical YAML text against metadata, without requiring a
        # YAML parser in the pinned application runtime.
        archive = citation.current_citation()
        given, family = archive.author_names
        expected = "\n".join([
            "cff-version: 1.2.0",
            'message: "If you use EpiCounty, cite the version-specific documentation archive below and cite the original data sources separately."',
            'title: "EpiCounty: County-Level Public Health Research and Analytics Platform"',
            "type: software",
            "authors:",
            f"  - family-names: {family}",
            f"    given-names: {given}",
            f'    orcid: "https://orcid.org/{archive.orcid}"',
            f'version: "{archive.version}"',
            'repository-code: "https://github.com/kollyjoe2002-lang/CountyHealth-Research-Copilot"',
            'url: "https://epicounty.us"',
            "preferred-citation:",
            "  type: report",
            f'  title: "{archive.title}"',
            "  authors:",
            f"    - family-names: {family}",
            f"      given-names: {given}",
            f'      orcid: "https://orcid.org/{archive.orcid}"',
            f"  year: {archive.year}",
            f'  doi: "{archive.doi}"',
            f'  url: "{archive.url}"',
            "  publisher:",
            f"    name: {archive.publisher}",
            "",
        ])
        self.assertEqual(
            (ROOT / "CITATION.cff").read_text(encoding="utf-8"), expected
        )
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn(archive.title, readme)
        self.assertIn(archive.url, readme)

    def test_scope_and_markdown(self):
        archive = citation.current_citation()
        rendered = citation.documentation_citation_markdown()
        self.assertIn("## Cite EpiCounty", rendered)
        self.assertIn(archive.apa, rendered)
        self.assertIn(citation.CITATION_SCOPE, rendered)
        self.assertIn("Cite the original data sources separately.", rendered)
        self.assertIn("documentation archive only", rendered)


class CitationPresentation(unittest.TestCase):
    def test_homepage_real_streamlit_and_all_formats(self):
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(str(ROOT / "app/streamlit_app.py")).run(timeout=45)
        self.assertFalse(at.exception)
        archive = citation.current_citation()
        self.assertIn(citation.CITATION_HEADING, [item.value for item in at.subheader])
        links = at.get("link_button")
        self.assertTrue(any(link.proto.url == archive.url for link in links))
        self.assertIn("EpiCounty V1.4.1", " ".join(item.value for item in at.caption))
        for style, expected in archive.formats().items():
            with self.subTest(style=style):
                at.radio(key="epicounty_citation_format").set_value(style).run(timeout=45)
                self.assertFalse(at.exception)
                self.assertTrue(any(code.proto.code_text == expected for code in at.get("code")))
        self.assertTrue(any(citation.CITATION_SCOPE in item.value for item in at.caption))

    def test_actual_markdown_and_docx_exports(self):
        import matplotlib
        matplotlib.use("Agg")
        from docx import Document
        from ai.report_writer import write_research_report, report_to_markdown
        from ai.exporter import export_docx_bytes, export_markdown_bytes
        from scripts.utilities.check_v1_4_scientific_presentation import bundle, STUDY_SCOPE
        report = write_research_report(bundle())
        archive = citation.current_citation()
        doc = Document(BytesIO(export_docx_bytes(report)))
        outputs = (
            report_to_markdown(report),
            export_markdown_bytes(report).decode("utf-8"),
            "\n".join(p.text for p in doc.paragraphs),
        )
        for output in outputs:
            self.assertEqual(output.count(archive.url), 1)
            self.assertIn(citation.CITATION_HEADING, output)
            self.assertIn(archive.apa, output)
            self.assertIn(citation.CITATION_SCOPE, output)
            self.assertIn(STUDY_SCOPE, output)
        self.assertNotIn(archive.doi, report.methods)
        self.assertNotIn(archive.doi, " ".join(report.findings))


if __name__ == "__main__":
    unittest.main(verbosity=2)
