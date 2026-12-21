"""Traduction par règles entre séquences de glosses ASL et anglais.

Principes de sécurité :
  * aucune invention : un mot sans signe connu est marqué « hors vocabulaire » ;
  * la séquence de glosses reconnue est toujours renvoyée à côté de la phrase anglaise ;
  * les règles sont simples, explicites et testées (tests/test_gloss_english.py).
"""

from __future__ import annotations

import re
from typing import Iterable

# Gloss (nom de classe du modèle) -> forme anglaise lisible.
GLOSS_TO_EN: dict[str, str] = {
    "hesheit": "he/she", "weus": "we", "minemy": "my", "yourself": "yourself",
    "thankyou": "thank you", "callonphone": "call on the phone", "haveto": "have to",
    "glasswindow": "window", "frenchfries": "french fries", "icecream": "ice cream",
    "owie": "it hurts", "shhh": "be quiet", "potty": "toilet", "TV": "TV",
    "BLOOD": "blood", "COUGH": "cough", "DIZZY": "dizzy", "DOCTOR": "doctor", "HEADACHE": "headache",
    "HOSPITAL": "hospital", "MEDICINE": "medicine", "NURSE": "nurse", "PAIN": "pain",
}
WH_WORDS = {"where", "who", "why", "what", "when", "how", "which"}
TIME_GLOSSES = {"now", "later", "tomorrow", "yesterday", "morning", "night", "before", "after", "time"}

# Anglais -> gloss. Uniquement des équivalences sûres (même signe ASL).
EN_SYNONYMS: dict[str, str] = {
    "hi": "hello", "hey": "hello", "goodbye": "bye", "thanks": "thankyou", "thank": "thankyou",
    "yeah": "yes", "yep": "yes", "nope": "no", "ok": "fine", "okay": "fine",
    "mother": "mom", "mommy": "mom", "mum": "mom", "father": "dad", "daddy": "dad",
    "grandmother": "grandma", "grandfather": "grandpa", "kid": "child", "children": "child",
    "he": "hesheit", "she": "hesheit", "it": "hesheit", "him": "hesheit", "her": "hesheit",
    "we": "weus", "us": "weus", "my": "minemy", "mine": "minemy",
    "toilet": "potty", "bathroom": "potty", "restroom": "potty",
    "television": "TV", "tv": "TV", "window": "glasswindow", "phone": "callonphone",
    "fries": "frenchfries", "angry": "mad", "glad": "happy", "unhappy": "sad",
    "tired": "sleepy", "ill": "sick", "unwell": "sick", "hurt": "owie", "hurts": "owie",
    "physician": "DOCTOR", "doc": "DOCTOR", "medication": "MEDICINE", "medications": "MEDICINE",
    "meds": "MEDICINE", "pill": "MEDICINE", "pills": "MEDICINE", "ache": "PAIN", "aches": "PAIN",
    "painful": "PAIN", "dizziness": "DIZZY", "bleeding": "BLOOD", "coughing": "COUGH",
    "must": "haveto", "need": "haveto",
}
# Mots anglais sans signe propre en ASL (articles, copule, auxiliaires) : ignorés.
EN_DROP = {"a", "an", "the", "is", "are", "am", "was", "were", "be", "been", "being", "do", "does",
           "did", "to", "of", "very", "so", "just", "really", "please?"}
NEGATIONS = {"not", "no", "never", "don't", "dont", "doesn't", "doesnt", "can't", "cant", "isn't",
             "isnt", "aren't", "arent", "won't", "wont", "didn't", "didnt"}
_TOKEN = re.compile(r"[a-zA-Z]+(?:'[a-z]+)?|\d+")

# Mots qui ne sont jamais épelés : mots-outils et verbes courants sans contenu médical.
_NO_SPELL = set(
    "i me my mine we you your the a an and or but is are am was were be been do does did have has had feel feeling feels "
    "get got to of in on at for with it this that there here very so can could will would should often really just also "
    "not no yes since from when where what how long much many some any if then than too again today yesterday tomorrow now "
    "being take takes taking took keep keeps need needs want wants call calls tell show let know think thinks like come go "
    "see look use used tried started start stop stopped anything something someone anyone every each other another about after "
    "before during while because maybe might may must shall into onto over under still yourself myself problem problems "
    "symptom symptoms day days week weeks month months time times say says said become becomes happen happens happened bring "
    "give gives make makes making well good sure enough ever even only more most less such own quite rather thing things lot "
    "lots bit little please hello thanks thank okay".split())


def _stems(w: str) -> set[str]:
    out = {w}
    for suf in ("ing", "ed", "es", "s", "ly"):
        if w.endswith(suf) and len(w) - len(suf) >= 2:
            base = w[: -len(suf)]
            out |= {base, base + "e"}
            if len(base) > 2 and base[-1] == base[-2]:
                out.add(base[:-1])
    return out


def is_spellable(word: str) -> bool:
    """Mot plausiblement médical (lettres seules, 4-16 lettres, ni mot-outil ni forme fléchie d'un mot-outil)."""
    w = word.lower()
    return w.isascii() and w.isalpha() and 4 <= len(w) <= 16 and not (_stems(w) & _NO_SPELL)


# --------------------------------------------------------------------- ASL -> anglais
def gloss_label(g: str) -> str:
    if g.startswith("FS_"):  # mot épelé lettre par lettre (voir asl_med.fs_motion)
        return g[3:].lower() + " (épelé)"
    return GLOSS_TO_EN.get(g, g.lower())


def glosses_to_english(glosses: Iterable[str]) -> dict:
    """Assemble une phrase anglaise lisible à partir d'une suite de glosses reconnues.

    Règles : WH-question en fin de phrase ASL -> déplacée en tête + « ? » ;
    marqueurs temporels conservés en tête ; doublons consécutifs supprimés.
    """
    seq = [g for g in glosses if g]
    dedup: list[str] = []
    for g in seq:
        if not dedup or dedup[-1] != g:
            dedup.append(g)
    if not dedup:
        return {"gloss": "", "english": "", "rules": []}
    rules = []
    words = [gloss_label(g) for g in dedup]
    question = False
    wh = [i for i, g in enumerate(dedup) if g.lower() in WH_WORDS]
    if wh:
        i = wh[-1]
        w = words.pop(i)
        words.insert(0, w)
        question = True
        if i != 0:
            rules.append("Mot interrogatif ASL en fin de phrase placé en tête (anglais)")
    sentence = " ".join(words)
    sentence = sentence[:1].upper() + sentence[1:]
    sentence += "?" if question else "."
    return {"gloss": " ".join(g.upper() for g in dedup), "english": sentence, "rules": rules}


# --------------------------------------------------------------------- anglais -> ASL
def _lemma_candidates(w: str) -> list[str]:
    c = [w]
    if w.endswith("ies") and len(w) > 4:
        c.append(w[:-3] + "y")
    if w.endswith("es") and len(w) > 3:
        c.append(w[:-2])
    if w.endswith("s") and len(w) > 3:
        c.append(w[:-1])
    if w.endswith("ing") and len(w) > 5:
        c += [w[:-3], w[:-3] + "e", w[:-4]]
    if w.endswith("ed") and len(w) > 4:
        c += [w[:-2], w[:-1], w[:-3]]
    return c


def english_to_glosses(text: str, vocabulary: Iterable[str], spell: bool = False, max_spell: int = 3) -> dict:
    """Convertit une phrase anglaise en suite de glosses DISPONIBLES dans `vocabulary`.

    Ordre ASL simplifié : temps en tête, mot interrogatif en fin, négation après le prédicat.
    Avec ``spell=True``, un mot médical sans signe (au plus ``max_spell``) devient un gloss ``FS_MOT`` (épellation
    générée) à sa place dans la phrase ; les mots-outils et verbes courants ne sont jamais épelés.
    """
    n_spell = 0
    vocab = list(vocabulary)
    lookup = {v.lower(): v for v in vocab}
    tokens, glosses, warnings = [], [], []
    raw = text or ""
    for w in _TOKEN.findall(raw.replace("’", "'")):
        lw = w.lower()
        if lw.isdigit():
            tokens.append({"word": w, "gloss": None, "status": "nombre"})
            continue
        if lw in NEGATIONS:
            g = lookup.get("not") or lookup.get("no")
            tokens.append({"word": w, "gloss": g, "status": "négation" if g else "hors_vocabulaire"})
            if g:
                glosses.append(g)
            continue
        if lw in {"i", "me", "you", "your", "yours"}:
            # Signes de pointage (index vers soi / vers l'autre) : absents des données
            # d'entraînement -> signalés, jamais inventés.
            tokens.append({"word": w, "gloss": None, "status": "pointage_non_couvert"})
            continue
        if lw in EN_DROP:
            tokens.append({"word": w, "gloss": None, "status": "ignoré"})
            continue
        g = None
        for cand in [lw] + _lemma_candidates(lw):
            if cand in lookup:
                g = lookup[cand]; break
            syn = EN_SYNONYMS.get(cand)
            if syn and syn.lower() in lookup:
                g = lookup[syn.lower()]; break
        if g:
            tokens.append({"word": w, "gloss": g, "status": "signe"})
            glosses.append(g)
        elif spell and n_spell < max_spell and is_spellable(lw):
            n_spell += 1
            tokens.append({"word": w, "gloss": "FS_" + lw.upper(), "status": "épelé"})
            glosses.append("FS_" + lw.upper())
        else:
            tokens.append({"word": w, "gloss": None, "status": "hors_vocabulaire"})
    # Réordonnancement ASL simplifié
    time_g = [g for g in glosses if g.lower() in TIME_GLOSSES]
    wh_g = [g for g in glosses if g.lower() in WH_WORDS]
    rest = [g for g in glosses if g not in time_g and g not in wh_g]
    ordered = time_g + rest + wh_g
    if any(ch.isdigit() for ch in raw) or re.search(r"\b(mg|ml|mcg|tablets?|doses?)\b", raw, re.I):
        warnings.append("Nombre ou dosage détecté : non traduit en ASL, à communiquer par écrit.")
    if any(t["status"] == "pointage_non_couvert" for t in tokens):
        warnings.append("Pronoms I/ME/YOU = signes de pointage non couverts par les données : montrer du doigt.")
    if not ordered:
        warnings.append("Aucun mot du vocabulaire signable reconnu.")
    return {"tokens": tokens, "glosses": ordered, "warnings": warnings}
