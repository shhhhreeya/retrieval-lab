"""Experiment: ek PDF page ka image Gemini (vision) ko do, dekho wo figures/tables/formulas se kya nikalta hai.

  python -m experiments.vision_probe ..\\data\\bahdanau_nmt.pdf --page 5
  python -m experiments.vision_probe ..\\data\\bahdanau_nmt.pdf --page 5 --dpi 200
Output experiments/out/<pdf>_p<page>.md me bhi save hota hai.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pymupdf

from app.vision import MODEL as LLM_MODEL, describe, render_page as _render  # prompt/model pipeline jaisa hi

def render_page(pdf: str, page: int, dpi: int) -> bytes:
    with pymupdf.open(pdf) as doc:
        if not 1 <= page <= len(doc):
            raise SystemExit(f"{pdf} me {len(doc)} pages hain, page {page} nahi mila.")
    return _render(pdf, page, dpi)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("--page", type=int, required=True)
    ap.add_argument("--dpi", type=int, default=150)
    a = ap.parse_args()

    png = render_page(a.pdf, a.page, a.dpi)
    print(f"page image: {len(png) / 1024:.0f} KB at {a.dpi} dpi | model: {LLM_MODEL}\n")
    text = describe(png)
    out = Path(__file__).parent / "out" / f"{Path(a.pdf).stem}_p{a.page}.md"
    out.write_text(text, encoding="utf-8")
    print(text)
    print(f"\n[saved -> {out}]")


if __name__ == "__main__":
    main()
