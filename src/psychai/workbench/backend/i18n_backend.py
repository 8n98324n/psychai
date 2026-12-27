"""Thin re-export shim delegating localization to the core `psychai.i18n` library."""

from psychai.i18n import (
    LANG_DIRECTIVES,
    LocalizationManager,
    configure_matplotlib_for_lang,
    get_active_lang,
    get_matplotlib_font_preamble,
    get_viz_language_rule,
    localize_output_obj,
    localize_output_text,
    localize_prompt_for_lang,
    normalize_lang,
    plot_tr,
    set_active_lang,
)

__all__ = [
    "LANG_DIRECTIVES",
    "LocalizationManager",
    "configure_matplotlib_for_lang",
    "get_active_lang",
    "get_matplotlib_font_preamble",
    "get_viz_language_rule",
    "localize_output_obj",
    "localize_output_text",
    "localize_prompt_for_lang",
    "normalize_lang",
    "plot_tr",
    "set_active_lang",
]
