import csv
from pathlib import Path
import re

import numpy as np
from pypdf import PdfReader
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_readme_local_links_and_images_exist():
    text = (ROOT / "README.md").read_text()
    paths = re.findall(r"\]\(([^)]+)\)|src=\"([^\"]+)\"", text)
    for pair in paths:
        target = next(x for x in pair if x)
        if not target.startswith(("http:", "https:", "#")):
            assert (ROOT / target.split("#")[0]).is_file(), target
    assert "docs/assets/elvis.png" in text
    assert "docs/assets/doraemon-and-friends.png" in text
    assert "docs/assets/banner.png" in text


def test_checked_paper_has_all_figures_and_no_private_paths():
    reader = PdfReader(ROOT / "paper/sfd_preprint.pdf")
    assert len(reader.pages) == 64
    text = "\n".join(page.extract_text() for page in reader.pages)
    for forbidden in ("/Users/", "/var/folders/", "/private/", "SHA256", "sha256"):
        assert forbidden not in text


def test_paper_title_and_public_code_link():
    title = "Stratified Flow Distributions: Branch Probabilities and Likelihood Computation"
    reader = PdfReader(ROOT / "paper/sfd_preprint.pdf")
    assert reader.metadata.title == title
    assert title in (ROOT / "README.md").read_text()
    assert title in (ROOT / "CITATION.cff").read_text()
    links = [annotation.get_object().get("/A", {}).get("/URI", "")
             for page in reader.pages for annotation in page.get("/Annots", [])]
    assert "https://github.com/ElvisCuiHan/stratified-flow-distributions" in links


def test_banner_renders_from_released_data(tmp_path):
    import json
    from PIL import Image
    from scripts.generate_repository_banner import render
    render(tmp_path)
    with Image.open(tmp_path / "banner.png") as image:
        assert image.size == (1920, 615)
        assert np.asarray(image.convert("RGB")).std() > 10
    assert (tmp_path / "banner.svg").is_file()
    contract = json.loads((tmp_path / "banner_sources.json").read_text())
    assert contract["new_fits"] == 0
    assert contract["doraemon"]["observations"] == 1600
    assert contract["elvis"]["components"] == 35


def test_reference_histogram_rows_are_training_only():
    with (ROOT / "data/derived/reference_histograms.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1500
    assert {r["split"] for r in rows} == {"train"}
    assert {r["rep"] for r in rows} == {"1"}
    for scenario in {r["scenario"] for r in rows}:
        assert sum(r["scenario"] == scenario for r in rows) == 500


def test_download_failure_does_not_leave_partial_archive(tmp_path, monkeypatch):
    from scripts import download_pbmc3k
    def unavailable(*args, **kwargs):
        raise OSError("simulated unavailable source")
    monkeypatch.setattr(download_pbmc3k.urllib.request, "urlopen", unavailable)
    output = tmp_path / "counts.tar.gz"
    with pytest.raises(OSError):
        download_pbmc3k.download(output)
    assert not output.exists()


def test_download_refuses_to_overwrite_existing_file(tmp_path):
    from scripts.download_pbmc3k import download
    output = tmp_path / "counts.tar.gz"
    output.write_bytes(b"preserved")
    with pytest.raises(FileExistsError):
        download(output)
    assert output.read_bytes() == b"preserved"


def test_readme_api_example():
    from flowdistribution import cartoon_face
    law = cartoon_face()
    x = law.rvs(40, random_state=42)
    assert np.isfinite(law.logpdf(x, n_grid=64)).all()
    np.testing.assert_allclose(law.responsibilities(x, n_grid=64).sum(axis=1), 1)
    finite = law.discretize(n_grid=64)
    assert np.isfinite(finite.logpdf(finite.rvs(10, random_state=42))).all()


def test_reproduction_pins_match_formal_archive():
    import json
    tomllib = pytest.importorskip("tomllib")
    config = json.loads((ROOT / "paper/evidence/revision_formal/pbmc/run_parameters.json").read_text())
    with (ROOT / "pyproject.toml").open("rb") as stream:
        requirements = tomllib.load(stream)["project"]["optional-dependencies"]["reproduce"]
    for library, name in (("numpy", "numpy"), ("scipy", "scipy"), ("sklearn", "scikit-learn")):
        assert f"{name}=={config['runtime'][library]}" in requirements


def test_classifier_replay_rejects_incompatible_version(monkeypatch):
    import sklearn
    from scripts.audit_revision_pilots import require_classifier_version
    monkeypatch.setattr(sklearn, "__version__", "1.4.2")
    with pytest.raises(RuntimeError, match="require scikit-learn 1.9.0"):
        require_classifier_version({"runtime": {"sklearn": "1.9.0"}})


def test_classifier_replay_accepts_matching_version(monkeypatch):
    import sklearn
    from scripts.audit_revision_pilots import require_classifier_version
    monkeypatch.setattr(sklearn, "__version__", "1.9.0")
    require_classifier_version({"runtime": {"sklearn": "1.9.0"}})
