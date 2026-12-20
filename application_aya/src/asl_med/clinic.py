"""Comptes soignants, dossiers patients et consultations (stockage local JSON).

Données sensibles : tout reste sur cet ordinateur, dans <data>/clinic/ (par défaut outputs/,
exclu de git). Mots de passe : scrypt salé (jamais stockés en clair). Jetons de session :
aléatoires, seule leur empreinte SHA-256 est enregistrée, expiration 12 h.
Chaque médecin ne voit que ses propres patients et consultations.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import threading
import time
import uuid
from pathlib import Path

TOKEN_TTL = 12 * 3600
_lock = threading.Lock()


def _number(ps: dict) -> bool:
    """Attribue un n° de dossier P-AAAA-NNNN (séquentiel par année, unique sur ce poste) aux dossiers
    qui n'en ont pas encore, dans l'ordre de création. Ne modifie jamais un numéro existant."""
    changed = False
    for p in sorted(ps.values(), key=lambda q: q.get("created", "")):
        if p.get("file_number"):
            continue
        year = p.get("created", "")[:4] if p.get("created", "")[:4].isdigit() else time.strftime("%Y")
        used = [int(q["file_number"].rsplit("-", 1)[1]) for q in ps.values()
                if re.fullmatch(rf"P-{year}-\d{{4,}}", q.get("file_number") or "")]
        p["file_number"] = f"P-{year}-{max(used, default=0) + 1:04d}"
        changed = True
    return changed


def _scrypt(password: str, salt: bytes) -> str:
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2 ** 14, r=8, p=1, dklen=32).hex()


def _clean(v, n=120) -> str:
    return re.sub(r"[\x00-\x1f]", " ", str(v or "")).strip()[:n]


class Clinic:
    def __init__(self, root: Path):
        self.dir = Path(root) / "clinic"
        self.dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------ fichiers JSON
    def _load(self, name: str) -> dict:
        p = self.dir / f"{name}.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    def _save(self, name: str, data: dict) -> None:
        p = self.dir / f"{name}.json"
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(p)

    # ------------------------------------------------------------ comptes
    def register(self, username: str, name: str, password: str, specialty: str = "") -> dict:
        u = _clean(username, 40).lower()
        if not re.fullmatch(r"[a-z0-9._-]{3,40}", u):
            raise ValueError("Identifiant : 3 à 40 caractères (lettres, chiffres, . _ -)")
        if len(password or "") < 8:
            raise ValueError("Mot de passe : 8 caractères minimum")
        if not _clean(name):
            raise ValueError("Nom du médecin obligatoire")
        with _lock:
            docs = self._load("doctors")
            if u in docs:
                raise ValueError("Cet identifiant existe déjà")
            salt = secrets.token_bytes(16)
            docs[u] = {"name": _clean(name), "specialty": _clean(specialty), "salt": salt.hex(),
                       "hash": _scrypt(password, salt), "created": time.strftime("%Y-%m-%d %H:%M:%S")}
            self._save("doctors", docs)
        return self.public(u)

    def public(self, u: str) -> dict:
        d = self._load("doctors").get(u)
        return {"username": u, "name": d["name"], "specialty": d.get("specialty", "")} if d else None

    def login(self, username: str, password: str) -> str | None:
        u = _clean(username, 40).lower()
        d = self._load("doctors").get(u)
        if not d or not hmac.compare_digest(_scrypt(password or "", bytes.fromhex(d["salt"])), d["hash"]):
            return None
        token = secrets.token_urlsafe(32)
        with _lock:
            toks = {k: v for k, v in self._load("tokens").items() if v["exp"] > time.time()}
            toks[hashlib.sha256(token.encode()).hexdigest()] = {"user": u, "exp": time.time() + TOKEN_TTL}
            self._save("tokens", toks)
        return token

    def user_for(self, token: str | None) -> str | None:
        if not token:
            return None
        t = self._load("tokens").get(hashlib.sha256(token.encode()).hexdigest())
        return t["user"] if t and t["exp"] > time.time() else None

    def logout(self, token: str | None) -> None:
        if not token:
            return
        with _lock:
            toks = self._load("tokens")
            toks.pop(hashlib.sha256(token.encode()).hexdigest(), None)
            self._save("tokens", toks)

    # ------------------------------------------------------------ patients
    def patients(self, doctor: str) -> list[dict]:
        with _lock:   # dossiers créés avant la numérotation automatique : on leur attribue un numéro
            allp = self._load("patients")
            if _number(allp):
                self._save("patients", allp)
        ps = [p for p in allp.values() if p["doctor"] == doctor]
        cons = self._load("consultations").values()
        for p in ps:
            mine = [c["started"] for c in cons if c["patient"] == p["id"]]
            p["n_consultations"], p["last"] = len(mine), max(mine) if mine else ""
        return sorted(ps, key=lambda p: (p["last"], p["created"]), reverse=True)

    def add_patient(self, doctor: str, info: dict) -> dict:
        last, first = _clean(info.get("last_name"), 60), _clean(info.get("first_name"), 60)
        dob = _clean(info.get("birth_date"), 10)
        if not last or not first:
            raise ValueError("Nom et prénom du patient obligatoires")
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", dob):
            raise ValueError("Date de naissance obligatoire")
        phone = _clean(info.get("phone"), 30)
        if len(re.sub(r"\D", "", phone)) < 8 or not re.fullmatch(r"[+\d][\d .()-]*", phone):
            raise ValueError("Téléphone obligatoire (8 chiffres minimum)")
        p = {"id": uuid.uuid4().hex[:10], "doctor": doctor, "last_name": last, "first_name": first, "birth_date": dob,
             "sex": _clean(info.get("sex"), 20), "file_number": "",
             "phone": phone, "allergies": _clean(info.get("allergies"), 300),
             "history": _clean(info.get("history"), 500), "created": time.strftime("%Y-%m-%d %H:%M:%S")}
        with _lock:
            ps = self._load("patients")
            if any(q["doctor"] == doctor and q["last_name"].lower() == last.lower() and q["first_name"].lower() == first.lower()
                   and q["birth_date"] == dob for q in ps.values()):
                raise ValueError("Ce patient existe déjà : sélectionnez-le dans « Patient existant »")
            ps[p["id"]] = p
            _number(ps)
            self._save("patients", ps)
        return p

    def patient(self, doctor: str, pid: str) -> dict | None:
        p = self._load("patients").get(pid)
        return p if p and p["doctor"] == doctor else None

    # ------------------------------------------------------------ consultations
    def start(self, doctor: str, pid: str, reason: str) -> dict:
        if not self.patient(doctor, pid):
            raise ValueError("Patient introuvable")
        if not _clean(reason):
            raise ValueError("Motif de consultation obligatoire")
        c = {"id": time.strftime("%Y%m%d%H%M%S") + "-" + secrets.token_hex(2), "doctor": doctor, "patient": pid,
             "reason": _clean(reason, 300), "started": time.strftime("%Y-%m-%d %H:%M:%S"), "ended": ""}
        with _lock:
            cs = self._load("consultations")
            cs[c["id"]] = c
            self._save("consultations", cs)
        return c

    def end(self, doctor: str, cid: str) -> None:
        with _lock:
            cs = self._load("consultations")
            if cid in cs and cs[cid]["doctor"] == doctor and not cs[cid]["ended"]:
                cs[cid]["ended"] = time.strftime("%Y-%m-%d %H:%M:%S")
                self._save("consultations", cs)

    def consultation(self, doctor: str, cid: str) -> dict | None:
        c = self._load("consultations").get(cid)
        return c if c and c["doctor"] == doctor else None

    def consultations(self, doctor: str, pid: str | None = None) -> list[dict]:
        cs = [c for c in self._load("consultations").values() if c["doctor"] == doctor and (not pid or c["patient"] == pid)]
        return sorted(cs, key=lambda c: c["started"], reverse=True)

    def forget(self, doctor: str, cids: list[str]) -> None:
        with _lock:
            cs = self._load("consultations")
            for cid in cids:
                if cid in cs and cs[cid]["doctor"] == doctor:
                    del cs[cid]
            self._save("consultations", cs)
