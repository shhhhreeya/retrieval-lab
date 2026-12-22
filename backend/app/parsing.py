"""PDF -> page-wise data (text, embedded images, page screenshot).

Page-wise isliye: citation me exact page number chahiye.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf as fitz  # PyMuPDF


@dataclass
class PageData:
    doc_id: str
    filename: str
    page_number: int            # 1-indexed (jo user PDF viewer me dekhta hai)
    text: str
    image_paths: list[str] = field(default_factory=list)
    page_image_path: str = ""   # poore page ka screenshot (formula/table citations ke liye)
    num_tables: int = 0


def file_doc_id(pdf_path: Path) -> str:
    """Content hash -> same file dobara upload ho to duplicate na bane."""
    return hashlib.sha1(pdf_path.read_bytes()).hexdigest()[:12]


def parse_pdf(
    pdf_path: str | Path,
    assets_dir: str | Path,
    render_dpi: int = 110,
    min_image_px: int = 100,
) -> list[PageData]:
    pdf_path = Path(pdf_path)
    doc_id = file_doc_id(pdf_path)
    out = Path(assets_dir) / doc_id
    (out / "pages").mkdir(parents=True, exist_ok=True)
    (out / "images").mkdir(parents=True, exist_ok=True)

    pages: list[PageData] = []
    with fitz.open(pdf_path) as doc:
        for i, page in enumerate(doc):
            pno = i + 1
            text = page.get_text("text").strip()

            # 1) page screenshot
            pix = page.get_pixmap(dpi=render_dpi)
            page_img = out / "pages" / f"p{pno:04d}.png"
            pix.save(page_img)

            # 2) embedded images (chhote icons/logos skip)
            image_paths: list[str] = []
            for j, img in enumerate(page.get_images(full=True)):
                info = doc.extract_image(img[0])
                if min(info["width"], info["height"]) < min_image_px:
                    continue
                p = out / "images" / f"p{pno:04d}_{j}.{info['ext']}"
                p.write_bytes(info["image"])
                image_paths.append(str(p))

            # 3) tables (PyMuPDF >= 1.23)
            try:
                num_tables = len(page.find_tables().tables)
            except Exception:
                num_tables = 0

            pages.append(
                PageData(
                    doc_id=doc_id,
                    filename=pdf_path.name,
                    page_number=pno,
                    text=text,
                    image_paths=image_paths,
                    page_image_path=str(page_img),
                    num_tables=num_tables,
                )
            )
    return pages
