"""Append the original vector poster to the latest formatted abstract for p016."""
from pathlib import Path
import re

from pypdf import PdfReader, PdfWriter

ROOT = Path(__file__).resolve().parents[1]
ABSTRACT = ROOT / "submission/p016 Abstract updated.pdf"
POSTER = ROOT / "Poster/poster.pdf"
OUTPUT = ROOT / "submission/ap016 Abstract and Poster.pdf"
# Confirmed by the IEEE publication-agreement email supplied by the author.
TITLE = "A Runtime Benchmark for Real-Time EEG Signal Processing"
AUTHORS = "S. Roy, J. Thomas, S. Darapaneni and A. Barik"


def publication_text(reader):
    value = " ".join((page.extract_text() or "") for page in reader.pages)
    value = re.sub(r"[¹²]", "", value)
    return " ".join(value.split())


def build():
    abstract, poster = PdfReader(ABSTRACT), PdfReader(POSTER)
    assert len(abstract.pages) == 2 and len(poster.pages) == 1
    assert tuple(poster.pages[0].mediabox) == (0, 0, 2880, 2160)
    for reader in (abstract, poster):
        value = publication_text(reader)
        assert TITLE in value
        # Word uses separate superscript runs; its PDF extracts these as digits.
        value = re.sub(r"(?<=[a-z])(?:1|2)(?=,| and | \|)", "", value)
        value = value.replace("A. Barik1", "A. Barik")
        assert AUTHORS in value
    with PdfWriter() as writer:
        writer.append(abstract, import_outline=False)
        writer.append(poster, import_outline=False)
        writer.add_metadata({"/Title": TITLE, "/Author": AUTHORS,
                             "/Subject": "IEEE SPMB 2026 p016: abstract and poster"})
        writer.write(OUTPUT)
    result = PdfReader(OUTPUT)
    assert len(result.pages) == 3
    for actual, original in zip(result.pages, [*abstract.pages, *poster.pages], strict=True):
        assert tuple(actual.mediabox) == tuple(original.mediabox)
        assert actual.get_contents().get_data() == original.get_contents().get_data()
    print(f"Created {OUTPUT.name}: two abstract pages, then the 40 × 30 inch vector poster")


if __name__ == "__main__":
    build()
