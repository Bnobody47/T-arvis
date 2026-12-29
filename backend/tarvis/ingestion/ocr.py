"""Optional local Tesseract OCR hook for scanned / image-only PDF pages.

Stays safely dormant when Tesseract or language packs (e.g. `amh.traineddata`)
are not installed on the host. Zero external Python package required (uses CLI).
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from tarvis.core import config


def get_ocr_status() -> dict[str, Any]:
    """Report whether local Tesseract OCR and requested languages are available."""
    tesseract_bin = shutil.which("tesseract")
    if not tesseract_bin:
        return {
            "enabled": config.ENABLE_OCR,
            "available": False,
            "languages": [],
            "reason": "Tesseract OCR is not installed on PATH.",
        }
    try:
        proc = subprocess.run(
            [tesseract_bin, "--list-langs"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
        langs = [ln for ln in lines if "available languages" not in ln.lower()]
        requested = [p.strip() for p in config.OCR_LANG.split("+") if p.strip()]
        missing = [lang for lang in requested if lang not in langs]
        return {
            "enabled": config.ENABLE_OCR,
            "available": proc.returncode == 0 and not missing,
            "languages": langs,
            "missing_languages": missing,
            "reason": (
                f"Missing Tesseract language pack(s): {', '.join(missing)}"
                if missing
                else None
            ),
        }
    except Exception as exc:
        return {
            "enabled": config.ENABLE_OCR,
            "available": False,
            "languages": [],
            "reason": str(exc),
        }


def ocr_pdf_page(pdf_page: Any, *, lang: str | None = None, dpi: int = 250) -> str:
    """Render a PyMuPDF page to PNG and run Tesseract CLI if enabled & installed."""
    if not config.ENABLE_OCR:
        return ""
    tesseract_bin = shutil.which("tesseract")
    if not tesseract_bin:
        return ""

    target_lang = (lang or config.OCR_LANG or "eng").strip()
    try:
        pix = pdf_page.get_pixmap(dpi=dpi)
        with tempfile.TemporaryDirectory(prefix="tarvis_ocr_") as tmpdir:
            img_path = Path(tmpdir) / "page.png"
            pix.save(str(img_path))
            proc = subprocess.run(
                [tesseract_bin, str(img_path), "stdout", "-l", target_lang],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=60,
                check=False,
            )
            if proc.returncode != 0:
                return ""
            return (proc.stdout or "").strip()
    except Exception:
        return ""
