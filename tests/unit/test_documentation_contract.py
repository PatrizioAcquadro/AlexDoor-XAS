"""Reviewers can reach every wiki page and follow repository links in a clean checkout."""

import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[2]
WIKI = ROOT / "knowledge/wiki"


def _destinations(page):
    content = page.read_text()
    assert "[[" not in content, f"{page.name}: use relative Markdown links"
    for link in re.findall(r"\[[^\]]*\]\(([^)]+)\)", content):
        url = urlsplit(link)
        if url.scheme or url.netloc:
            continue
        target = (page.parent / unquote(url.path)).resolve() if url.path else page
        assert target.is_relative_to(ROOT) and target.exists(), f"{page.name}: {link}"
        if url.fragment and target.suffix == ".md":
            headings = re.findall(r"^#{1,6}[ \t]+(.+)$", target.read_text(), re.MULTILINE)
            anchors = {
                re.sub(r"[^\w -]", "", h.strip().lower()).replace(" ", "-") for h in headings
            }
            assert unquote(url.fragment) in anchors, f"{page.name}: {link}"
        yield target


def test_documentation_links_and_wiki_index():
    pages = set(WIKI.rglob("*.md"))
    index = WIKI / "index.md"
    guides = {
        ROOT / "README.md",
        ROOT / "datasets/README.md",
        ROOT / "outputs/README.md",
        ROOT / "outputs/generated/README.md",
        ROOT / "outputs/evidence/README.md",
    }
    links = {page: set(_destinations(page)) for page in pages | guides}
    assert not pages - links[index] - {index, WIKI / "log.md"}
