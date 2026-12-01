"""Gettext catalogs for API text. Source strings stay English until a response is built."""

import logging
from contextvars import ContextVar
from functools import cache
from gettext import GNUTranslations, NullTranslations
from io import BytesIO
from pathlib import Path
from string import Formatter

logger = logging.getLogger(__name__)
LOCALES_DIR = Path(__file__).parent / "locales"
current_translations: ContextVar[NullTranslations | None] = ContextVar("translations", default=None)


def gettext(message: str) -> str:
    """Translate in the current request; CLI commands and workers default to English."""
    translations = current_translations.get()
    # gettext("") returns the catalog header, so empty text must bypass the lookup.
    return translations.gettext(message) if translations is not None and message else message


def N_(message: str) -> str:
    """Mark a source string for extraction without translating it at import time."""
    return message


def _placeholders(text: str) -> set[str] | None:
    try:
        return {field for _, field, _, _ in Formatter().parse(text) if field is not None}
    except ValueError:
        return None


@cache
def load_translations() -> dict[str, NullTranslations]:
    """Load shipped PO files once, compiling in memory so wheels and Docker work alike."""
    # Imported here so CLI commands and workers do not pay babel's import cost.
    from babel.messages.mofile import write_mo
    from babel.messages.pofile import read_po

    translations: dict[str, NullTranslations] = {"en": NullTranslations()}
    for path in sorted(LOCALES_DIR.glob("*.po")):
        # A broken catalog must not take down every endpoint; that language falls back to English.
        try:
            with path.open("rb") as source:
                catalog = read_po(source, abort_invalid=True)
            for message in catalog:
                # A renamed or dropped placeholder would make .format() raise; use the English source.
                if not isinstance(message.id, str) or not isinstance(message.string, str) or not message.string:
                    continue
                expected = _placeholders(message.id)
                if expected and _placeholders(message.string) != expected:
                    logger.warning("Ignoring %s translation of %r: placeholders differ", path.name, message.id)
                    message.string = ""
            compiled = BytesIO()
            write_mo(compiled, catalog)
            compiled.seek(0)
            translations[path.stem.replace("_", "-").lower()] = GNUTranslations(compiled)
        except Exception:
            logger.exception("Skipping unreadable translation catalog %s", path.name)
    return translations


def select_language(accept_language: str, available: dict[str, NullTranslations]) -> str:
    """Honor language preferences and quality weights, with English as the fallback."""
    preferences = []
    for item in accept_language.split(","):
        language, _, parameter = item.strip().partition(";")
        quality = 1.0
        if parameter:
            key, _, value = parameter.strip().partition("=")
            if key.lower() != "q":
                continue
            try:
                quality = float(value)
            except ValueError:
                continue
        if 0 < quality <= 1:
            preferences.append((language.strip().replace("_", "-").lower(), quality))
    for language, _ in sorted(preferences, key=lambda preference: preference[1], reverse=True):
        if language == "*":
            return "en"
        while language:
            if language in available:
                return language
            language = language.rpartition("-")[0]
    return "en"
