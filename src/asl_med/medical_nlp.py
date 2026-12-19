"""Rule-based medical text <-> gloss conversion (no external model required).

text_to_glosses : "I have a sore throat and a headache" -> ["SORE THROAT", "HEADACHE"]
glosses_to_text : ["PAIN", "STOMACH"] -> readable English for the doctor

It is intentionally transparent and auditable (medical context: a silent
guess is worse than an explicit "not covered"). Words that do not map to the
30-gloss vocabulary are returned in ``unknown`` instead of being dropped.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# surface form (lower-case, may be multi-word) -> canonical gloss
SYNONYMS: dict[str, str] = {
    # people / places
    "doctor": "DOCTOR", "doctors": "DOCTOR", "dr": "DOCTOR", "physician": "DOCTOR",
    "nurse": "NURSE", "nurses": "NURSE",
    "hospital": "HOSPITAL", "clinic": "HOSPITAL", "hospitals": "HOSPITAL",
    "dentist": "DENTIST", "dental": "DENTIST",
    "emergency": "EMERGENCY", "emergency room": "EMERGENCY", "er": "EMERGENCY", "urgent": "EMERGENCY",
    # symptoms
    "pain": "PAIN", "painful": "PAIN", "ache": "PAIN", "aches": "PAIN", "aching": "PAIN",
    "hurt": "HURT", "hurts": "HURT", "hurting": "HURT", "sore": "HURT",
    "sick": "SICK", "ill": "SICK", "unwell": "SICK", "nauseous": "SICK", "nausea": "SICK",
    "cough": "COUGH", "coughs": "COUGH", "coughing": "COUGH",
    "headache": "HEADACHE", "headaches": "HEADACHE", "migraine": "HEADACHE",
    "dizzy": "DIZZY", "dizziness": "DIZZY", "lightheaded": "DIZZY",
    "vomit": "VOMIT", "vomiting": "VOMIT", "throw up": "VOMIT", "throwing up": "VOMIT", "threw up": "VOMIT",
    "blood": "BLOOD", "bleeding": "BLOOD", "bleed": "BLOOD",
    "cold": "COLD", "flu": "COLD",
    "infection": "INFECTION", "infected": "INFECTION",
    "allergy": "ALLERGY", "allergic": "ALLERGY", "allergies": "ALLERGY",
    "breathe": "BREATHE", "breathing": "BREATHE", "breath": "BREATHE", "short of breath": "BREATHE",
    "pregnant": "PREGNANT", "pregnancy": "PREGNANT", "expecting": "PREGNANT",
    "diabetes": "DIABETES", "diabetic": "DIABETES",
    "heart attack": "HEART ATTACK",
    "heart": "HEART", "stomach": "STOMACH", "belly": "STOMACH", "tummy": "STOMACH",
    "sore throat": "SORE THROAT", "throat": "THROAT",
    "tooth": "TOOTH", "teeth": "TOOTH",
    # care
    "medicine": "MEDICINE", "medication": "MEDICINE", "medications": "MEDICINE", "drug": "MEDICINE",
    "drugs": "MEDICINE", "pills": "MEDICINE", "pill": "MEDICINE", "prescription": "MEDICINE",
    "surgery": "SURGERY", "operation": "SURGERY",
    "therapy": "THERAPY", "physiotherapy": "THERAPY",
    "help": "HELP", "assist": "HELP",
    "health": "HEALTH", "healthy": "HEALTH",
}

# words that carry no medical content and are expected to be dropped silently
FUNCTION_WORDS = set(
    "i me my mine we you your the a an and or but is are am was were be been do does did have has had "
    "feel feeling feels get got to of in on at for with it this that there here very so please can could "
    "will would should often really just also not no yes since from when where what how long much many "
    "some any if then than too again today yesterday tomorrow now been being im ive id dont cant "
    "hello hi thanks thank okay ok".split()
)

NEGATIONS = {"no", "not", "dont", "don't", "cannot", "cant", "can't", "never", "without"}

# longest-first so "sore throat" wins over "throat"
_PHRASES = sorted(SYNONYMS, key=lambda s: -len(s))

SYMPTOM_GLOSSES = {"PAIN", "HURT", "COUGH", "DIZZY", "HEADACHE", "VOMIT", "SICK", "COLD", "INFECTION",
                   "SORE THROAT", "ALLERGY"}


@dataclass
class TextToGloss:
    glosses: list[str] = field(default_factory=list)
    unknown: list[str] = field(default_factory=list)
    negated: bool = False  # a negation was seen: sign output may flip the meaning


def _tokenize(text: str) -> list[str]:
    text = text.lower().replace("’", "'")
    return re.findall(r"[a-z']+", text)


def text_to_glosses(text: str) -> TextToGloss:
    toks = _tokenize(text)
    res = TextToGloss()
    i = 0
    while i < len(toks):
        matched = False
        for phrase in _PHRASES:
            words = phrase.split()
            if toks[i : i + len(words)] == words:
                g = SYNONYMS[phrase]
                if not res.glosses or res.glosses[-1] != g:
                    res.glosses.append(g)
                i += len(words)
                matched = True
                break
        if matched:
            continue
        w = toks[i]
        if w in NEGATIONS:
            res.negated = True
        elif w not in FUNCTION_WORDS and w not in res.unknown:
            res.unknown.append(w)
        i += 1
    return res


def glosses_to_text(glosses: list[str]) -> str:
    """Readable English for the clinician from a recognised gloss sequence.

    Deliberately conservative: it lists what was signed and does not invent
    grammar (negation, tense, severity) that the recogniser cannot see.
    """
    if not glosses:
        return ""
    names = [g.lower() for g in glosses]
    prefix = "Patient reports" if any(g in SYMPTOM_GLOSSES for g in glosses) else "Patient signed"
    return f"{prefix}: " + ", ".join(names) + "."
