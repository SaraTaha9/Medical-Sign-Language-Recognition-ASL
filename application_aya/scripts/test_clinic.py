"""Test des comptes médecins, dossiers patients, consultations et historique protégé.
Tourne sur un dossier TEMPORAIRE (ASL_DATA_DIR) : les données réelles ne sont jamais touchées.
Lancement : D:/conda_envs/asl-med/python.exe scripts/test_clinic.py
"""

import os, sys, tempfile, secrets
from pathlib import Path
tmp = tempfile.mkdtemp(); os.environ["ASL_DATA_DIR"] = tmp
(Path(tmp) / "conversations").mkdir(); (Path(tmp) / "conversations" / "ancienne.jsonl").write_text('{"t":"x","speaker":"patient","text":"old"}\n', encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "webapp")); sys.path.insert(0, str(ROOT / "src"))
import server
from starlette.testclient import TestClient
pw = secrets.token_urlsafe(12)  # mot de passe de test généré, jamais affiché
a, b = TestClient(server.app), TestClient(server.app)
assert a.get("/api/history").status_code == 401 and a.get("/api/patients").status_code == 401
assert a.post("/api/auth/register", json={"username": "dr.a", "name": "Dr A", "password": "court"}).status_code == 400
r = a.post("/api/auth/register", json={"username": "dr.a", "name": "Dr A", "password": pw}); assert r.json()["ok"], r.text
assert a.post("/api/auth/register", json={"username": "dr.a", "name": "X", "password": pw}).status_code == 400
assert b.post("/api/auth/login", json={"username": "dr.a", "password": "faux-faux-faux"}).status_code == 401
assert "hash" in (Path(tmp) / "clinic" / "doctors.json").read_text() and pw not in (Path(tmp) / "clinic" / "doctors.json").read_text()
assert a.post("/api/patients", json={"last_name": "Alami", "first_name": "Sara"}).status_code == 400  # date manquante
assert a.post("/api/patients", json={"last_name": "Alami", "first_name": "Sara", "birth_date": "1990-04-02"}).status_code == 400  # téléphone manquant
pt = a.post("/api/patients", json={"last_name": "Alami", "first_name": "Sara", "birth_date": "1990-04-02", "phone": "+212 6 12 34 56 78", "allergies": "pénicilline", "file_number": "X"}).json()["patient"]
import re as _re, time as _t
assert _re.fullmatch(rf"P-{_t.strftime('%Y')}-0001", pt["file_number"]), pt["file_number"]
pt2 = a.post("/api/patients", json={"last_name": "Idrissi", "first_name": "Ali", "birth_date": "1980-01-01", "phone": "0612345678"}).json()["patient"]
assert pt2["file_number"].endswith("-0002")
assert a.post("/api/consultations", json={"patient": pt["id"], "reason": ""}).status_code == 400
c = a.post("/api/consultations", json={"patient": pt["id"], "reason": "Céphalées"}).json()["consultation"]
assert a.post("/api/history", json={"session": "inconnue", "text": "x"}).status_code == 400
assert a.post("/api/history", json={"session": c["id"], "speaker": "patient", "gloss": "HEADACHE", "text": "I have a headache."}).json()["ok"]
h = a.get(f"/api/history?session={c['id']}").json(); assert len(h["items"]) == 1
assert h["sessions"][0]["patient_name"] == "ALAMI Sara" and any(s.get("legacy") for s in h["sessions"])
assert len(a.get("/api/history?session=ancienne").json()["items"]) == 1
# un autre médecin ne voit rien
b.post("/api/auth/register", json={"username": "dr.b", "name": "Dr B", "password": pw})
assert b.get("/api/patients").json()["patients"] == [] and b.get(f"/api/history?session={c['id']}").json()["items"] == []
assert b.post("/api/consultations", json={"patient": pt["id"], "reason": "x"}).status_code == 400
assert b.post("/api/history", json={"session": c["id"], "text": "x"}).status_code == 400
assert a.get("/api/patients").json()["patients"][0]["n_consultations"] == 1
a.post("/api/auth/logout"); assert a.get("/api/history").status_code == 401
print("comptes, patients, consultations, cloisonnement entre médecins, historique protégé -> OK")
assert a.post("/api/auth/login", json={"username": "dr.a", "password": pw}).json()["ok"]
d = a.post("/api/patients", json={"last_name": "alami", "first_name": "SARA", "birth_date": "1990-04-02", "phone": "0612345678"}); assert d.status_code == 400 and "existe" in d.json()["reason"]
print("doublon refusé -> OK")
