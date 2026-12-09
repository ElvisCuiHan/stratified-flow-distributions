from pathlib import Path
import re
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]


def test_named_pdf_and_ai_disclosure():
    pdf = PdfReader(ROOT / "paper/sfd_preprint.pdf")
    authors = ["Elvis Han Cui", "Yuhan Evelyn Pan", "Lyeutsaon Zhuang Liu"]
    assert pdf.metadata["/Author"] == "; ".join(authors)
    first = re.sub(r"\s+", " ", pdf.pages[0].extract_text())
    assert all(name in first for name in authors)
    for expected in ("College of Environmental and Resource Sciences",
                     "Zhejiang University Alumni Association", "zhuang@zuaa.zju.edu.cn"):
        assert expected in first
    main = (ROOT / "paper/main.tex").read_text()
    assert r"\author[3,4]{\fnm{Lyeutsaon Zhuang} \sur{Liu}}" in main
    assert r"\author*[1]{\fnm{Elvis Han} \sur{Cui}}" in main
    text = "\n".join(page.extract_text() for page in pdf.pages)
    prose = re.sub(r"\s+", " ", text)
    assert ("ChatGPT and Codex assisted with manuscript drafting and editing, "
            "code development, and numerical checks.") in prose
    assert ("The authors are responsible for the scientific content and its "
            "verification.") not in prose
    assert "Under review as submission to TMLR" not in text
    assert "Not submitted" not in text
    assert "Appendix Appendix" not in text
    assert not re.search(r"/Users/|/var/folders/|SHA[- ]?256", text, re.I)


def test_local_readme_links():
    for target in re.findall(r"`([^`]+\.(?:md|yml|txt|pdf))`", (ROOT / "README.md").read_text()):
        if target.startswith("paper/build/"):
            continue  # Documented compiler outputs are not archive inputs.
        assert (ROOT / target).is_file(), target


def test_theory_and_figure_inputs_retained():
    figures = {p.stem for p in (ROOT / "paper/figures").glob("*.pdf")}
    assert len(figures) == 16
    assert {"revision_identification", "revision_curved", "revision_pbmc"} <= figures
    for name in ("theory_calculus", "theory_inference", "theory_numerics", "theory_tails", "related_work"):
        assert (ROOT / "paper" / (name + ".tex")).is_file()
