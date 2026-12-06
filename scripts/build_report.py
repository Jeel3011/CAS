"""Render docs/final_report.md to a print-ready HTML file and PDF.

Markdown -> HTML (python-markdown, tables + fenced code), LaTeX math rendered by KaTeX
(loaded from a CDN, so the build needs network access), then printed to PDF with headless
Google Chrome.

    python scripts/build_report.py            # -> docs/final_report.html, docs/final_report.pdf
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "docs" / "final_report.md"
HTML = ROOT / "docs" / "final_report.html"
PDF = ROOT / "docs" / "final_report.pdf"
CHROME_CANDIDATES = ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "google-chrome", "chromium",
                     "chromium-browser"]

CSS = """
@page { size: A4; margin: 18mm 17mm 18mm 17mm; }
body { font-family: "Charter", "Georgia", serif; font-size: 10.4pt; line-height: 1.42; color: #191919; }
h1.title { font-size: 19pt; margin: 0 0 4pt 0; text-align: center; }
p.subtitle { text-align: center; font-size: 11.5pt; margin: 0; }
p.authors, p.date { text-align: center; font-size: 10pt; color: #444; margin: 2pt 0; }
h2 { font-size: 13pt; margin: 16pt 0 5pt 0; border-bottom: 1px solid #ccc; padding-bottom: 2pt; break-after: avoid; }
h3 { font-size: 11pt; margin: 11pt 0 4pt 0; break-after: avoid; }
p { margin: 4pt 0 6pt 0; text-align: justify; }
table { border-collapse: collapse; margin: 6pt auto 9pt auto; font-size: 8.9pt; break-inside: avoid; }
th, td { border-top: 1px solid #bbb; border-bottom: 1px solid #bbb; padding: 2.5pt 6pt; text-align: left; vertical-align: top; }
th { background: #f3f3f3; }
code { font-family: "Menlo", monospace; font-size: 8.6pt; }
pre { background: #f6f6f6; padding: 6pt 8pt; font-size: 7.6pt; line-height: 1.3; white-space: pre-wrap; break-inside: avoid; }
figure { margin: 8pt auto 10pt auto; text-align: center; break-inside: avoid; }
figure img { max-width: 100%; }
figcaption { font-size: 8.8pt; color: #333; margin-top: 3pt; }
ul, ol { margin: 3pt 0 6pt 0; padding-left: 18pt; }
li { margin: 1.5pt 0; }
.katex { font-size: 1.0em; }
.katex-display { margin: 6pt 0; font-size: 0.93em; }
"""

KATEX = """
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"
  onload="renderMathInElement(document.body,{delimiters:[{left:'$$',right:'$$',display:true},{left:'$',right:'$',display:false}],throwOnError:false});document.body.setAttribute('data-math','done');"></script>
"""


def front_matter(text: str) -> tuple[dict, str]:
    meta = {}
    if text.startswith("---"):
        head, body = text[3:].split("\n---", 1)
        for line in head.strip().splitlines():
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip().strip('"')
        return meta, body
    return meta, text


LIST_RE = re.compile(r"^(\s*)([-*+]|\d+\.)\s")


def normalise_lists(text: str) -> str:
    """python-markdown needs a blank line before a list and 4-space nesting; GitHub-style markdown does not."""
    out, in_code, prev = [], False, ""
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
        if not in_code:
            n = len(line) - len(line.lstrip(" "))
            if line.strip() and 0 < n < 4:
                line = " " * 4 + line.lstrip(" ")
            elif line.strip() and 4 < n < 8:
                line = " " * 8 + line.lstrip(" ")
            if LIST_RE.match(line) and prev.strip() and not LIST_RE.match(prev) and not prev.startswith(" "):
                out.append("")
        out.append(line)
        prev = line
    return "\n".join(out)


def build() -> None:
    meta, body = front_matter(SRC.read_text())
    body = normalise_lists(body)
    # 1) protect math from the markdown parser
    store: list[str] = []

    def keep(m):
        store.append(m.group(0))
        return f"@@MATH{len(store) - 1}@@"

    body = re.sub(r"\$\$.+?\$\$", keep, body, flags=re.S)
    body = re.sub(r"(?<![\\$])\$(?!\s)([^$\n]+?)(?<!\s)\$", keep, body)
    # 2) figures with captions and numbering
    n = [0]

    def fig(m):
        n[0] += 1
        cap, src, width = m.group(1), m.group(2), m.group(3) or "90%"
        return (f'\n<figure><img src="{src}" style="width:{width}"><figcaption><b>Figure {n[0]}.</b> {cap}'
                f"</figcaption></figure>\n")

    body = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)(?:\{width=([0-9.]+%)\})?", fig, body)
    html = markdown.markdown(body, extensions=["tables", "fenced_code", "sane_lists"])
    for i, m in enumerate(store):
        html = html.replace(f"@@MATH{i}@@", m.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
    head = (f'<h1 class="title">{meta.get("title", "")}</h1><p class="subtitle">{meta.get("subtitle", "")}</p>'
            f'<p class="authors">{meta.get("authors", "")}</p><p class="date">{meta.get("date", "")}</p>')
    HTML.write_text(f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{meta.get('title', 'Report')}</title>"
                    f"<style>{CSS}</style>{KATEX}</head><body>{head}{html}</body></html>")
    print("wrote", HTML.relative_to(ROOT))
    chrome = next((c for c in CHROME_CANDIDATES if Path(c).exists() or shutil.which(c)), None)
    if chrome is None:
        print("Chrome not found: open the HTML in a browser and print to PDF.")
        return
    subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--virtual-time-budget=15000",
                    "--run-all-compositor-stages-before-draw", f"--print-to-pdf={PDF}", HTML.as_uri()],
                   check=True, capture_output=True)
    print("wrote", PDF.relative_to(ROOT))


if __name__ == "__main__":
    sys.exit(build())
