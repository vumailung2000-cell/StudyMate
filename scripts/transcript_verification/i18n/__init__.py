"""Centralized i18n loader for StudyMate Transcript Verification (vi, en, zh-TW)."""
from __future__ import annotations

import json
from pathlib import Path

I18N_DIR = Path(__file__).resolve().parent
SUPPORTED_LOCALES = ("vi", "en", "zh-TW")
DEFAULT_LOCALE = "vi"


def load_locale(locale: str) -> dict[str, str]:
    if locale not in SUPPORTED_LOCALES:
        raise ValueError(f"Unsupported locale: {locale!r}. Choose from {SUPPORTED_LOCALES}.")
    path = I18N_DIR / f"{locale}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def load_all_locales() -> dict[str, dict[str, str]]:
    return {locale: load_locale(locale) for locale in SUPPORTED_LOCALES}


def validate_locales(locales: dict[str, dict[str, str]] | None = None) -> list[str]:
    """Return a list of validation errors (missing/extra/empty keys across locales)."""
    data = locales if locales is not None else load_all_locales()
    errors: list[str] = []
    base_keys = set(data[DEFAULT_LOCALE].keys())

    for locale, mapping in data.items():
        keys = set(mapping.keys())
        missing = sorted(base_keys - keys)
        extra = sorted(keys - base_keys)
        if missing:
            errors.append(f"{locale}: missing keys {missing}")
        if extra:
            errors.append(f"{locale}: extra keys {extra}")
        for k, v in mapping.items():
            if not isinstance(v, str) or not v.strip():
                errors.append(f"{locale}: empty translation for {k}")

    return errors
