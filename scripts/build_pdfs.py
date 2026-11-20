#!/usr/bin/env python
"""Build submission PDFs from the markdown manuscript set.

Outputs:
  docs/manuscript_v6.pdf                 (JCIM main document)
  docs/manuscript_supplement_v6.pdf      (SI, separate file per JCIM policy)
  docs/preprint_chemrxiv.pdf             (manuscript + SI combined, for ChemRxiv)

Markdown -> HTML (python-markdown, tables) -> PDF (xhtml2pdf, reportlab).
Fonts: DejaVu Sans shipped with matplotlib (covers Greek + math symbols).
Reference markers ^[N](#refN) become superscript N.
"""
from __future__ import annotations
import re
from pathlib import Path
import markdown
from PIL import Image
from xhtml2pdf import pisa

# A4 portrait at the margins set in CSS below: 21cm - 2*2.2cm of content.
CONTENT_WIDTH_IN = (21.0 - 2 * 2.2) / 2.54

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reports"


# Manuscript sources are kept out of the published tree. docs/ ships only the
# built PDFs. SRC is gitignored, so a fresh clone has the PDFs but not the
# markdown they were built from.
SRC = ROOT / "_local" / "manuscript_src"
OUT = ROOT / "docs"


def _md(name: str) -> Path:
    """Resolve a manuscript markdown from the private source folder."""
    for cand in (SRC / name, ROOT / "docs" / name, R / name):
        if cand.exists():
            return cand
    raise FileNotFoundError(
        f"{name} not found. Manuscript sources live in {SRC}, which is not "
        "published; docs/ carries the built PDFs only.")
FONTS = Path(__import__("matplotlib").get_data_path()) / "fonts" / "ttf"

CSS = f"""
@font-face {{ font-family: DejaVu; src: url('{FONTS / "DejaVuSans.ttf"}'); }}
@font-face {{ font-family: DejaVu; src: url('{FONTS / "DejaVuSans-Bold.ttf"}'); font-weight: bold; }}
@font-face {{ font-family: DejaVu; src: url('{FONTS / "DejaVuSans-Oblique.ttf"}'); font-style: italic; }}
@page {{ size: a4 portrait; margin: 2.2cm 2.2cm 2.6cm 2.2cm; }}
body {{ font-family: DejaVu; font-size: 9.5pt; line-height: 1.5; color: #111; }}
h1 {{ font-size: 14pt; line-height: 1.3; margin-top: 0; }}
h2 {{ font-size: 12pt; margin-top: 18pt; margin-bottom: 4pt; }}
h3 {{ font-size: 10.5pt; margin-top: 12pt; margin-bottom: 3pt; }}
p {{ margin-top: 4pt; margin-bottom: 4pt; text-align: justify; }}
img {{ margin: 6pt 0 2pt 0; }}
table {{ border-collapse: collapse; width: 100%; font-size: 8pt; margin: 6pt 0 10pt 0; }}
th, td {{ border: 0.6pt solid #888; padding: 2.5pt 4pt; }}
th {{ background-color: #ececec; font-weight: bold; }}
hr {{ color: #bbb; }}
sup {{ font-size: 7pt; }}
blockquote {{ margin-left: 14pt; color: #444; }}
.footer {{ font-size: 8pt; color: #777; text-align: center; }}
"""

TEMPLATE = """<html><head><meta charset="utf-8"><style>{css}</style></head>
<body>{body}
<p class="footer">page <pdf:pagenumber> of <pdf:pagecount></p>
</body></html>"""


def _size_images(html: str, base: Path) -> str:
    """Give every <img> an absolute path and an explicit size.

    xhtml2pdf resolves relative sources against the working directory, not the
    document, and it does not honour max-width. Each figure is therefore
    resolved against the markdown file's own directory and scaled to its
    natural size, capped at the page's content width so wide figures do not
    overflow the margin.
    """
    def fix(m):
        src = m.group(1)
        path = (base / src).resolve()
        if not path.exists():
            raise FileNotFoundError(f"figure not found for the PDF: {path}")
        with Image.open(path) as im:
            dpi = im.info.get("dpi", (300, 300))[0] or 300
            w_in, h_in = im.size[0] / dpi, im.size[1] / dpi
        if w_in > CONTENT_WIDTH_IN:
            h_in *= CONTENT_WIDTH_IN / w_in
            w_in = CONTENT_WIDTH_IN
        return (f'<img src="{path}" width="{w_in * 72:.1f}" '
                f'height="{h_in * 72:.1f}" />')
    return re.sub(r'<img[^>]*src="([^"]+)"[^>]*/?>', fix, html)


# Wording that must differ between the journal submission and the preprint.
# The body is a single source; only these blocks are swapped when building
# preprint_chemrxiv.pdf. Each entry must match the manuscript exactly, and the
# build fails loudly if one stops matching, so the two versions cannot drift
# apart silently.
PREPRINT_SUBSTITUTIONS = [
    (
        "**AI-tool use disclosure (ACS policy).** AI-assisted tools were used for "
        "analysis-code generation, manuscript drafting and independent numerical "
        "verification. All results, claims and text were reviewed, verified and "
        "approved by the authors, who take full responsibility for the content.",

        "**AI-tool use disclosure.** This work used AI coding assistants throughout. "
        "OpenCode and Claude Code (Anthropic Claude models) were used to generate and "
        "revise the analysis scripts in the released repository, to draft and revise "
        "manuscript text, and to run automated verification passes that checked numeric "
        "claims in the manuscript against the frozen analysis artifacts. The research "
        "question, the experimental design, the choice of evaluation conditions and the "
        "conclusions are the authors'. Every analysis script and every frozen artifact "
        "is released, so all reported numbers can be recomputed independently of the "
        "tools used to produce them. The authors reviewed and approved all content and "
        "take full responsibility for it, including any errors the tools introduced."
    ),
]


def md_to_html(md_path: Path, preprint: bool = False) -> str:
    t = md_path.read_text()
    if preprint:
        for old, new in PREPRINT_SUBSTITUTIONS:
            if old not in t:
                continue
            t = t.replace(old, new)
    # superscript reference markers
    t = re.sub(r"\^\[(\d+)\]\(#ref\d+\)", r"<sup>\1</sup>", t)
    t = re.sub(r"\^(\d+)", r"<sup>\1</sup>", t)
    html = markdown.markdown(t, extensions=["tables", "sane_lists"])
    return _size_images(html, md_path.parent)


def build(name: str, sections: list[Path], preprint: bool = False) -> None:
    if preprint:
        # every substitution must still match somewhere, or the two versions
        # have drifted and the preprint would silently keep the journal wording
        joined = "\n".join(p.read_text() for p in sections)
        missing = [old[:60] for old, _ in PREPRINT_SUBSTITUTIONS if old not in joined]
        if missing:
            raise SystemExit(
                "preprint substitution no longer matches the manuscript:\n  "
                + "\n  ".join(missing)
                + "\nUpdate PREPRINT_SUBSTITUTIONS in this script.")
    body = "<pdf:nextpage/>".join(md_to_html(p, preprint) for p in sections)
    html = TEMPLATE.format(css=CSS, body=body)
    out = OUT / name
    with open(out, "wb") as f:
        status = pisa.CreatePDF(html, dest=f, encoding="utf-8")
    n_err = getattr(status, "err", None)
    print(f"{out.name}: {'OK' if not n_err else f'{n_err} pisa errors'} "
          f"({out.stat().st_size // 1024} KB)")


def _targets():
    """Build v6 when it exists, otherwise fall back to v5."""
    if (_md("manuscript_v6.md")).exists():
        sup = ("manuscript_supplement_v6.md"
               if (_md("manuscript_supplement_v6.md")).exists()
               else "manuscript_supplement_v5.md")
        return [("manuscript_v6.pdf", ["manuscript_v6.md"]),
                ("manuscript_supplement_v6.pdf", [sup]),
                ("preprint_chemrxiv.pdf", ["manuscript_v6.md", sup])]
    return [("manuscript_v5.pdf", ["manuscript_v5.md"]),
            ("manuscript_supplement_v5.pdf", ["manuscript_supplement_v5.md"]),
            ("preprint_chemrxiv.pdf", ["manuscript_v5.md",
                                       "manuscript_supplement_v5.md"])]


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for _out, _srcs in _targets():
        build(_out, [_md(x) for x in _srcs],
              preprint=_out.startswith("preprint_"))
