"""Conversion sécurisée d'un texte anglais vers une séquence de signes ASL du vocabulaire."""

from __future__ import annotations

import re
from typing import Any

from asl_med.vocab import EVERYDAY, MEDICAL, NEGATION, STOPWORDS, SYNONYMS

_CANONICAL_LOOKUP: dict[str, str] = {
    **{sign.lower(): sign for sign in MEDICAL},
    **{sign.lower(): sign for sign in EVERYDAY},
}

_TOKEN_PATTERN = re.compile(r"[^\W_]+(?:'[^\W_]+)?", flags=re.UNICODE)
_DOSAGE_UNIT_PATTERN = re.compile(
    r"\b(?:mg|ml|g|mcg|comprim[eé]s?|tablets?|doses?)\b",
    flags=re.IGNORECASE,
)

WARNING_NEGATION = (
    "Négation détectée : la grammaire ASL n'est pas modélisée, "
    "faire valider par un interprète."
)
WARNING_NUMBER_OR_DOSAGE = (
    "Nombre ou dosage détecté : non pris en charge, "
    "ne pas se fier à cette traduction."
)
WARNING_NO_SIGN = "Aucun mot du vocabulaire reconnu."


def _normalize_text(text: str) -> str:
    """Met en minuscules et uniformise les apostrophes typographiques."""
    return text.lower().replace("\u2019", "'").replace("\u2018", "'")


def _extract_words(normalized_text: str) -> list[str]:
    """Découpe en mots alphanumériques en retirant la ponctuation externe."""
    return _TOKEN_PATTERN.findall(normalized_text)


def _is_negation_word(word: str) -> bool:
    return word in NEGATION or word.replace("'", "") in NEGATION


def _resolve_sign(word: str) -> str | None:
    if word in _CANONICAL_LOOKUP:
        return _CANONICAL_LOOKUP[word]
    mapped = SYNONYMS.get(word)
    if mapped is not None:
        return _CANONICAL_LOOKUP.get(mapped.lower(), mapped)
    return None


def text_to_signs(text: str) -> dict[str, Any]:
    """Traduit une phrase anglaise en tokens annotés et avertissements de sécurité.

    Ne devine jamais un mot absent du vocabulaire ou des synonymes définis.
    """
    raw_text = text or ""
    normalized = _normalize_text(raw_text)
    words = _extract_words(normalized)

    tokens: list[dict[str, str | None]] = []
    negation_indices: list[int] = []
    sign_indices: list[int] = []

    for idx, word in enumerate(words):
        if _is_negation_word(word):
            negation_indices.append(idx)

        sign = _resolve_sign(word)
        if sign is not None:
            tokens.append({"word": word, "sign": sign, "status": "signe"})
            sign_indices.append(idx)
        elif word in STOPWORDS:
            tokens.append({"word": word, "sign": None, "status": "ignoré"})
        else:
            tokens.append({"word": word, "sign": None, "status": "hors_vocabulaire"})

    warnings: list[str] = []

    # Règle 1 : négation présente avec au moins un autre signe reconnu
    if negation_indices and any(
        sign_idx != neg_idx
        for neg_idx in negation_indices
        for sign_idx in sign_indices
    ):
        warnings.append(WARNING_NEGATION)

    # Règle 2 : chiffre ou unité de dose détecté
    has_digit = any(ch.isdigit() for ch in raw_text)
    has_dosage_unit = bool(_DOSAGE_UNIT_PATTERN.search(raw_text))
    if has_digit or has_dosage_unit:
        warnings.append(WARNING_NUMBER_OR_DOSAGE)

    # Règle 3 : aucun signe reconnu
    if not sign_indices:
        warnings.append(WARNING_NO_SIGN)

    return {"tokens": tokens, "warnings": warnings}
