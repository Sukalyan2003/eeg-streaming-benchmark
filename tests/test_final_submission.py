"""Check the actual combined publication PDF, including its vector page content."""
from pypdf import PdfReader

from submission.build_final_submission import ABSTRACT, AUTHORS, OUTPUT, POSTER, TITLE


def test_combined_pdf_preserves_sources_in_order_and_publication_metadata():
    sources = [*PdfReader(ABSTRACT).pages, *PdfReader(POSTER).pages]
    combined = PdfReader(OUTPUT)
    assert len(combined.pages) == 3
    assert combined.metadata.title == TITLE
    assert combined.metadata.author == AUTHORS
    for actual, source in zip(combined.pages, sources, strict=True):
        assert tuple(actual.mediabox) == tuple(source.mediabox)
        assert actual.get_contents().get_data() == source.get_contents().get_data()
        assert actual.extract_text() == source.extract_text()
        for reference in actual["/Resources"]["/Font"].values():
            font = reference.get_object()
            assert font.get("/Subtype") != "/Type3"
            if font.get("/Subtype") == "/Type0":
                font = font["/DescendantFonts"][0].get_object()
            descriptor = font["/FontDescriptor"].get_object()
            assert any(k in descriptor for k in ("/FontFile", "/FontFile2", "/FontFile3"))


def test_publication_manuscripts_link_to_the_benchmark_repository():
    repository = "https://github.com/Sukalyan2003/eeg-streaming-benchmark"
    for name in ("revised_paper.pdf", "ap016 Extended Abstract and Poster.pdf"):
        manuscript = PdfReader(OUTPUT.with_name(name))
        links = {
            annotation.get_object().get("/A", {}).get("/URI")
            for page in manuscript.pages
            for annotation in page.get("/Annots", [])
        }
        assert repository in links, name
