"""Version-bound documentation citation; independent of analytical evidence."""
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CITATION_HEADING = "Cite EpiCounty"
CITATION_SCOPE = (
    "Platform citation: this DOI identifies the EpiCounty documentation archive, "
    "not the underlying data, a source-code archive, or scientific validation of "
    "the report. Cite the original data sources separately. CC BY 4.0 applies "
    "to the documentation archive only."
)


@dataclass(frozen=True)
class DocumentationCitation:
    version: str
    title: str
    author: str
    orcid: str
    date: str
    doi: str
    publisher: str
    license: str

    @property
    def url(self) -> str:
        return f"https://doi.org/{self.doi}"

    @property
    def year(self) -> str:
        return self.date[:4]

    @property
    def author_names(self) -> tuple[str, str]:
        given, family = self.author.rsplit(" ", 1)
        return given, family

    @property
    def apa(self) -> str:
        given, family = self.author_names
        initials = " ".join(name[0] + "." for name in given.split())
        return f"{family}, {initials} ({self.year}). {self.title}. {self.publisher}. {self.url}"

    @property
    def vancouver(self) -> str:
        given, family = self.author_names
        initials = "".join(name[0] for name in given.split())
        return f"{family} {initials}. {self.title} [Internet]. {self.publisher}; {self.year}. Available from: {self.url}"

    @property
    def chicago(self) -> str:
        given, family = self.author_names
        return f'{family}, {given}. {self.year}. "{self.title}." {self.publisher}. {self.url}'

    @property
    def bibtex(self) -> str:
        given, family = self.author_names
        return (
            f"@misc{{{family.lower()}{self.year}epicounty,\n"
            f"  author = {{{family}, {given}}},\n"
            f"  title = {{{{{self.title}}}}},\n"
            f"  year = {{{self.year}}},\n"
            f"  publisher = {{{self.publisher}}},\n"
            f"  version = {{{self.version}}},\n"
            f"  doi = {{{self.doi}}},\n"
            f"  url = {{{self.url}}}\n"
            "}"
        )

    def formats(self) -> dict[str, str]:
        return {"APA": self.apa, "Vancouver": self.vancouver,
                "Chicago": self.chicago, "BibTeX": self.bibtex}


_ARCHIVES = {
    "1.4.1": DocumentationCitation(
        version="1.4.1",
        title="EpiCounty: County-Level Public Health Research and Analytics Platform - Version 1.4.1 Documentation Archive",
        author="Kolade Oluwatoyin Folami",
        orcid="0009-0007-2305-3390",
        date="2026-12-29",
        doi="10.5281/zenodo.25771459",
        publisher="Zenodo",
        license="CC BY 4.0",
    )
}


def current_citation() -> DocumentationCitation | None:
    """Never silently assign an older archive DOI to another app version."""
    version = (PROJECT_ROOT / "VERSION").read_text(encoding="utf-8").strip()
    return _ARCHIVES.get(version)


def documentation_citation_markdown() -> str:
    archive = current_citation()
    if archive is None:
        return ""
    return f"\n## {CITATION_HEADING}\n\n{archive.apa}\n\n{CITATION_SCOPE}\n"
