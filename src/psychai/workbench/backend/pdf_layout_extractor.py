"""Thin re-export shim delegating PDF layout extraction to `psychai.document.pdf_layout_extractor`."""

from psychai.document.pdf_layout_extractor import (
    PdfLayoutExtractor,
    extract_pages_with_babeldoc,
    main,
)

__all__ = ["PdfLayoutExtractor", "extract_pages_with_babeldoc", "main"]
