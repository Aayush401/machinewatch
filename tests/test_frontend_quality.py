"""Lightweight static quality checks for frontend honesty copy, responsive CSS, and SEO."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"


def test_honest_frontend_and_decisions_copy() -> None:
    """UI copy and ADRs must avoid unprovable claims like 'zero test leakage' or 'production-ready'."""
    landing = (FRONTEND / "src" / "pages" / "LandingPage.tsx").read_text(encoding="utf-8")
    assert "zero test leakage" not in landing.lower()
    assert "strict time-ordered splits" in landing
    assert "single locked test" in landing

    decisions = (ROOT / "docs" / "DECISIONS.md").read_text(encoding="utf-8")
    for text in (landing, decisions):
        assert "production-ready" not in text.lower()


def test_seo_assets_and_document_titles() -> None:
    """Verify SEO meta tags, robots.txt, SVG favicon, and per-page document title hooks."""
    index_html = (FRONTEND / "index.html").read_text(encoding="utf-8")
    assert '<html lang="en">' in index_html
    assert 'name="description"' in index_html
    assert 'name="theme-color"' in index_html
    assert 'property="og:title"' in index_html
    assert 'name="twitter:card"' in index_html
    assert 'rel="icon" type="image/svg+xml" href="/favicon.svg"' in index_html

    robots = (FRONTEND / "public" / "robots.txt").read_text(encoding="utf-8")
    assert "User-agent: *" in robots
    assert "Allow: /" in robots
    assert (FRONTEND / "public" / "favicon.svg").exists()
    assert not (FRONTEND / "public" / "icons.svg").exists()

    for page in ("LandingPage.tsx", "ScorePage.tsx", "HistoryPage.tsx", "ModelPage.tsx"):
        content = (FRONTEND / "src" / "pages" / page).read_text(encoding="utf-8")
        assert "useDocumentTitle(" in content, f"{page} missing useDocumentTitle"


def test_responsive_header_rules() -> None:
    """Verify header uses 'Log a run', nowrap nav links, and 900px mobile/desktop switch."""
    layout = (FRONTEND / "src" / "components" / "Layout.tsx").read_text(encoding="utf-8")
    assert "Log a run" in layout
    assert "Score & Save" not in layout

    css = (FRONTEND / "src" / "index.css").read_text(encoding="utf-8")
    assert re.search(r"@media\s*\(min-width:\s*900px\)", css)
    assert re.search(r"\.nav-link\s*\{[^}]*white-space:\s*nowrap", css)
    assert re.search(r"\.brand-subtitle\s*\{[^}]*white-space:\s*nowrap", css)
    assert ".header-inner .mobile-menu-btn" in css
