"""Serveur local ASL Medical Translator (Starlette + uvicorn, CPU).

Lancement :
    D:/conda_envs/asl-med/python.exe -m uvicorn webapp.server:app --port 8000
puis ouvrir http://127.0.0.1:8000 dans Chrome ou Edge (caméra/micro autorisés sur localhost).
"""

from __future__ import annotations

import base64
import json
import os
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2
import numpy as np
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware.gzip import GZipMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route, WebSocketRoute
from starlette.staticfiles import StaticFiles
from starlette.websockets import WebSocket, WebSocketDisconnect

from asl_med.gloss_english import english_to_glosses, gloss_label, glosses_to_english
from asl_med.fs_motion import Speller, valid_word
from asl_med.holistic import HolisticExtractor
from asl_med import llm_translate
from asl_med.clinic import TOKEN_TTL, Clinic
from asl_med.recognizer import Recognizer, Segmenter, stack_frames

STATIC = Path(__file__).resolve().parent / "static"
LIB_DIR = ROOT / "assets" / "sign_library"
DATA_ROOT = Path(os.environ.get("ASL_DATA_DIR") or ROOT / "outputs")  # données locales, exclues de git
HIST_DIR = DATA_ROOT / "conversations"
CLINIC = Clinic(DATA_ROOT)
COOKIE = "asl_token"
CONF_MIN = 0.35  # en dessous : « signe incertain »

FS_LETTERS = ROOT / "assets" / "fingerspelling" / "letters.npz"
_state: dict = {"rec": None, "rec_error": None, "lib": None, "lib_meta": {}, "fs": None, "fs_error": None,
                "sp": None, "sp_error": None}


def recognizer() -> Recognizer | None:
    if _state["rec"] is None and _state["rec_error"] is None:
        try:
            _state["rec"] = Recognizer()
        except Exception as e:  # noqa: BLE001
            _state["rec_error"] = str(e)
    return _state["rec"]


def fingerspeller():
    """Modèle d'épellation (models/fingerspell/fs_model.pt), chargé à la demande."""
    if _state["fs"] is None:
        from asl_med.fingerspell import DEFAULT, Fingerspeller
        if not DEFAULT.is_file():
            _state["fs_error"] = "Modèle d'épellation pas encore entraîné (models/fingerspell/fs_model.pt absent)"
            return None
        try:
            _state["fs"], _state["fs_error"] = Fingerspeller(), None
        except Exception as e:  # noqa: BLE001
            _state["fs_error"] = str(e)
    return _state["fs"]


def library():
    if _state["lib"] is None and (LIB_DIR / "library.npz").exists():
        _state["lib"] = np.load(LIB_DIR / "library.npz")
        _state["lib_meta"] = json.loads((LIB_DIR / "library.json").read_text(encoding="utf-8"))["signs"]
    return _state["lib"]


def speller() -> Speller | None:
    """Épellation animée (mouvements générés à partir des formes de lettres) ; None si lettres ou bibliothèque absentes."""
    if _state["sp"] is None and _state["sp_error"] is None:
        lib = library()
        if lib is None or not FS_LETTERS.is_file():
            _state["sp_error"] = "bibliothèque de signes ou assets/fingerspelling/letters.npz absent"
        else:
            try:
                _state["sp"] = Speller(lib, _state["lib_meta"], FS_LETTERS)
            except Exception as e:  # noqa: BLE001
                _state["sp_error"] = str(e)
    return _state["sp"]


def decode_jpeg(data: bytes) -> np.ndarray | None:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    return None if img is None else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def interpret(pred: dict) -> dict:
    if not pred.get("ok"):
        return pred
    best = pred["top"][0]
    pred["gloss"] = best["gloss"]
    pred["label"] = gloss_label(best["gloss"])
    pred["uncertain"] = best["p"] < CONF_MIN
    return pred


# ----------------------------------------------------------------------------- routes
async def index(_: Request):
    return FileResponse(STATIC / "index.html")


async def status(_: Request):
    rec = await run_in_threadpool(recognizer)
    lib = library()
    return JSONResponse({
        "model": rec.info() if rec else None, "model_error": _state["rec_error"],
        "avatar_signs": sorted(lib.files) if lib is not None else [],
        "confidence_min": CONF_MIN,
        "avatar_vrm": (STATIC / "vendor" / "avatar.vrm").is_file(),
        "avatar_human": (STATIC / "vendor" / "avatar_human.glb").is_file(),
        "llm": llm_translate.status(),
        "fingerspell": fs.info() if (fs := fingerspeller()) else None, "fingerspell_error": _state["fs_error"],
        "spelling_avatar": speller() is not None, "spelling_avatar_error": _state["sp_error"],
    })


def _landmarks_from_jpegs(frames_b64, ts):
    with HolisticExtractor() as ex:
        ex.reset()
        items = []
        for b64, t in zip(frames_b64, ts):
            rgb = decode_jpeg(base64.b64decode(b64.split(",")[-1]))
            if rgb is not None:
                items.append((int(round(t * 30 / 1000)), ex.process_rgb(rgb)))
    return stack_frames(items) if len(items) >= 4 else None


async def fingerspell_clip(request: Request):
    """Épellation : frames JPEG (base64) -> top-3 des chaînes de lettres décodées (CTC)."""
    body = await request.json()
    fs = fingerspeller()
    if fs is None:
        return JSONResponse({"ok": False, "reason": _state["fs_error"]}, status_code=503)

    def work():
        seg = _landmarks_from_jpegs(body.get("frames", []), body.get("t", []))
        return fs.predict_landmarks(seg["lm"]) if seg else {"ok": False, "reason": "Pas assez d'images exploitables"}

    return JSONResponse(await run_in_threadpool(work))


async def recognize_clip(request: Request):
    """Mode enregistrement : liste de frames JPEG (base64) + horodatages (ms)."""
    body = await request.json()
    rec = recognizer()
    if rec is None:
        return JSONResponse({"ok": False, "reason": _state["rec_error"]}, status_code=503)
    frames_b64, ts = body.get("frames", []), body.get("t", [])

    def work():
        with HolisticExtractor() as ex:
            ex.reset()
            items = []
            for b64, t in zip(frames_b64, ts):
                rgb = decode_jpeg(base64.b64decode(b64.split(",")[-1]))
                if rgb is not None:
                    items.append((int(round(t * 30 / 1000)), ex.process_rgb(rgb)))
        if len(items) < 4:
            return {"ok": False, "reason": "Pas assez d'images exploitables"}
        seg = stack_frames(items)
        return interpret(rec.predict_landmarks(seg["frames"], seg["lm"]))

    return JSONResponse(await run_in_threadpool(work))


async def stream(ws: WebSocket):
    """Mode continu : le client envoie des frames JPEG binaires précédées de 8 octets
    d'horodatage (float64 ms) ; le serveur répond à chaque frame (contrôle de flux)."""
    await ws.accept()
    rec = recognizer()
    if rec is None:
        await ws.send_json({"type": "error", "reason": _state["rec_error"]})
        await ws.close(); return
    ex = await run_in_threadpool(HolisticExtractor)
    seg = Segmenter()
    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if msg.get("text"):
                cmd = json.loads(msg["text"])
                if cmd.get("cmd") == "flush":
                    s = seg.flush()
                    if s:
                        pred = await run_in_threadpool(rec.predict_landmarks, s["frames"], s["lm"])
                        await ws.send_json({"type": "sign", **interpret(pred)})
                elif cmd.get("cmd") == "reset":
                    seg.reset(); await run_in_threadpool(ex.reset)
                continue
            data = msg.get("bytes") or b""
            t_ms = float(np.frombuffer(data[:8], np.float64)[0])
            rgb = decode_jpeg(data[8:])
            if rgb is None:
                await ws.send_json({"type": "frame", "ok": False}); continue
            lmf = await run_in_threadpool(ex.process_rgb, rgb)
            out = seg.push(int(round(t_ms * 30 / 1000)), lmf)
            hands = [k for k in ("left_hand", "right_hand") if not np.isnan(lmf[k][0, 0])]
            # Landmarks 2D renvoyés pour l'affichage (mains + pose), coordonnées image normalisées.
            draw = {k: np.nan_to_num(lmf[k][:, :2], nan=-1).round(4).tolist() for k in ("left_hand", "right_hand", "pose")}
            seen = {"face": not np.isnan(lmf["face"][1, 0]), "left_hand": "left_hand" in hands,
                    "right_hand": "right_hand" in hands, "pose": not np.isnan(lmf["pose"][11, 0])}
            await ws.send_json({"type": "frame", "ok": True, "hands": hands, "seen": seen, "active": seg.active, "lm": draw})
            if out:
                pred = await run_in_threadpool(rec.predict_landmarks, out["frames"], out["lm"])
                await ws.send_json({"type": "sign", **interpret(pred)})
    except WebSocketDisconnect:
        pass
    finally:
        ex.close()


async def gloss2en(request: Request):
    body = await request.json()
    return JSONResponse(glosses_to_english(body.get("glosses", [])))


async def en2asl(request: Request):
    body = await request.json()
    lib = library()
    vocab = set(lib.files) if lib is not None else set()
    rec = recognizer()
    full_vocab = set(rec.classes) if rec else set()
    can_spell = speller() is not None
    res = english_to_glosses(body.get("text", ""), vocab | full_vocab, spell=can_spell)
    res["animations"] = [{"gloss": g, "available": g in vocab or (can_spell and g.startswith("FS_")), "label": gloss_label(g)}
                         for g in res["glosses"]]
    missing = [a["gloss"] for a in res["animations"] if not a["available"]]
    if missing:
        res["warnings"].append("Animation pas encore disponible pour : " + ", ".join(missing)
                               + " (reconnu par le modèle, clip de référence à importer depuis l'export Kaggle).")
    return JSONResponse(res)


def _vocab() -> set[str]:
    lib = library()
    rec = recognizer()
    return (set(lib.files) if lib is not None else set()) | (set(rec.classes) if rec else set())


async def ai_asl2en(request: Request):
    """ASL -> anglais par Claude, à partir des top-k réels de chaque signe reconnu."""
    body = await request.json()
    res = await run_in_threadpool(llm_translate.asl_to_english, body.get("positions", []), body.get("context", ""))
    if not res.get("ok"):  # repli honnête : traduction par règles sur le top-1
        top1 = [p["top"][0].get("gloss") or p["top"][0].get("text") for p in body.get("positions", []) if p.get("top")]
        top1 = [g for g in top1 if g]
        res["fallback"] = glosses_to_english(top1)
    return JSONResponse(res)


async def ai_en2asl(request: Request):
    """Anglais -> ASL par Claude, limité au vocabulaire signable ; animations réelles uniquement."""
    body = await request.json()
    lib = library()
    anim = set(lib.files) if lib is not None else set()
    res = await run_in_threadpool(llm_translate.english_to_asl, body.get("text", ""), _vocab(), gloss_label)
    can_spell = speller() is not None
    if res.get("ok"):
        for it in res["items"]:
            if it["kind"] == "fingerspell" and can_spell and valid_word(it.get("letters", "")):
                it["kind"], it["gloss"] = "sign", "FS_" + it["letters"].upper()  # joué comme un signe : épellation animée
                it["available"], it["label"] = True, gloss_label(it["gloss"])
                continue
            it["available"] = it["kind"] == "sign" and it["gloss"] in anim
            it["label"] = gloss_label(it["gloss"]) if it["gloss"] else ""
    return JSONResponse(res)


async def sign_motion(request: Request):
    g = request.path_params["gloss"]
    lib = library()
    if g.startswith("FS_"):  # épellation générée (mouvement construit à la demande, pas un enregistrement)
        sp = speller()
        if sp is None or not valid_word(g[3:]):
            return JSONResponse({"error": f"Épellation indisponible pour {g}"}, status_code=404)
        arr = sp.word_motion(g[3:])
        return JSONResponse({"gloss": g, "label": gloss_label(g), "fps": sp.fps, "meta": sp.meta,
                             "frames": np.nan_to_num(arr, nan=-9).round(3).tolist()})
    if lib is None or g not in lib.files:
        return JSONResponse({"error": f"Pas d'enregistrement de référence pour {g}"}, status_code=404)
    arr = lib[g].astype(np.float32)
    return JSONResponse({"gloss": g, "label": gloss_label(g), "fps": 30, "meta": _state["lib_meta"].get(g, {}),
                         "frames": np.nan_to_num(arr, nan=-9).round(4).tolist()})


def _sid(v) -> str:
    return "".join(c for c in str(v or "") if c.isalnum() or c in "-_")[:40]


def _read_session(sid: str) -> list[dict]:
    p = HIST_DIR / f"{sid}.jsonl"
    if not (sid and p.exists()):
        return []
    items = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    for k, it in enumerate(items):  # anciennes entrées sans identifiant : identifiant stable dérivé de la position
        it.setdefault("id", f"old{k}")
    return items


# ------------------------------------------------------------------ comptes médecins
def _doctor(request: Request) -> str | None:
    return CLINIC.user_for(request.cookies.get(COOKIE))


def _unauth() -> JSONResponse:
    return JSONResponse({"ok": False, "reason": "Connexion du médecin requise"}, status_code=401)


def _with_cookie(resp: JSONResponse, token: str) -> JSONResponse:
    resp.set_cookie(COOKIE, token, max_age=TOKEN_TTL, httponly=True, samesite="strict", path="/")
    return resp


async def auth_register(request: Request):
    b = await request.json()
    try:
        doc = CLINIC.register(b.get("username"), b.get("name"), b.get("password"), b.get("specialty", ""))
    except ValueError as e:
        return JSONResponse({"ok": False, "reason": str(e)}, status_code=400)
    return _with_cookie(JSONResponse({"ok": True, "doctor": doc}), CLINIC.login(doc["username"], b.get("password")))


async def auth_login(request: Request):
    b = await request.json()
    token = CLINIC.login(b.get("username"), b.get("password"))
    if not token:
        return JSONResponse({"ok": False, "reason": "Identifiant ou mot de passe incorrect"}, status_code=401)
    return _with_cookie(JSONResponse({"ok": True, "doctor": CLINIC.public(CLINIC.user_for(token))}), token)


async def auth_logout(request: Request):
    CLINIC.logout(request.cookies.get(COOKIE))
    resp = JSONResponse({"ok": True})
    resp.delete_cookie(COOKIE, path="/")
    return resp


async def auth_me(request: Request):
    u = _doctor(request)
    return JSONResponse({"ok": bool(u), "doctor": CLINIC.public(u) if u else None})


# ------------------------------------------------------------------ patients et consultations
async def patients(request: Request):
    u = _doctor(request)
    if not u:
        return _unauth()
    if request.method == "POST":
        try:
            return JSONResponse({"ok": True, "patient": CLINIC.add_patient(u, await request.json())})
        except ValueError as e:
            return JSONResponse({"ok": False, "reason": str(e)}, status_code=400)
    return JSONResponse({"ok": True, "patients": CLINIC.patients(u)})


async def consultations(request: Request):
    u = _doctor(request)
    if not u:
        return _unauth()
    if request.method == "POST":
        b = await request.json()
        try:
            c = CLINIC.start(u, b.get("patient"), b.get("reason"))
        except ValueError as e:
            return JSONResponse({"ok": False, "reason": str(e)}, status_code=400)
        return JSONResponse({"ok": True, "consultation": c, "patient": CLINIC.patient(u, c["patient"])})
    cid = request.query_params.get("id")
    if cid:
        c = CLINIC.consultation(u, cid)
        if not c:
            return JSONResponse({"ok": False, "reason": "Consultation introuvable"}, status_code=404)
        return JSONResponse({"ok": True, "consultation": c, "patient": CLINIC.patient(u, c["patient"])})
    return JSONResponse({"ok": True, "consultations": CLINIC.consultations(u, request.query_params.get("patient"))})


async def consultation_end(request: Request):
    u = _doctor(request)
    if not u:
        return _unauth()
    CLINIC.end(u, (await request.json()).get("id"))
    return JSONResponse({"ok": True})


# ------------------------------------------------------------------ historique (réservé au médecin connecté)
def _legacy_ids() -> set[str]:
    """Sessions enregistrées avant la connexion obligatoire (aucune consultation associée) : conservées en lecture."""
    owned = set(CLINIC._load("consultations"))
    return {q.stem for q in HIST_DIR.glob("*.jsonl")} - owned if HIST_DIR.exists() else set()


async def history(request: Request):
    u = _doctor(request)
    if not u:
        return _unauth()
    HIST_DIR.mkdir(parents=True, exist_ok=True)
    if request.method == "POST":
        body = await request.json()
        sid = _sid(body.get("session"))
        c = CLINIC.consultation(u, sid)
        if not c:
            return JSONResponse({"ok": False, "reason": "Aucune consultation ouverte pour ce patient"}, status_code=400)
        entry = {"id": uuid.uuid4().hex[:12], "t": time.strftime("%Y-%m-%d %H:%M:%S"), "speaker": body.get("speaker"),
                 "direction": body.get("direction"), "gloss": body.get("gloss"), "text": body.get("text"),
                 "glosses": body.get("glosses") or [], "doctor": u, "patient": c["patient"]}
        with (HIST_DIR / f"{sid}.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return JSONResponse({"ok": True, "session": sid, "item": entry})
    sid = _sid(request.query_params.get("session"))
    legacy = _legacy_ids()
    allowed = sid in legacy or CLINIC.consultation(u, sid) is not None
    if request.method == "DELETE":
        p = HIST_DIR / f"{sid}.jsonl"
        if not allowed:
            return JSONResponse({"ok": False, "reason": "Session introuvable"}, status_code=404)
        item = request.query_params.get("id")
        if item:
            keep = [it for it in _read_session(sid) if it["id"] != item]
            if keep:
                p.write_text("".join(json.dumps(it, ensure_ascii=False) + "\n" for it in keep), encoding="utf-8")
            elif p.exists():
                p.unlink()
        else:
            if p.exists():
                p.unlink()
            CLINIC.forget(u, [sid])
        return JSONResponse({"ok": True})
    pats = {p["id"]: p for p in CLINIC.patients(u)}
    sessions = []
    for c in CLINIC.consultations(u, request.query_params.get("patient")):
        pt = pats.get(c["patient"], {})
        sessions.append({"id": c["id"], "n": len(_read_session(c["id"])), "updated": c["started"][:16], "reason": c["reason"],
                         "patient": c["patient"], "patient_name": f"{pt.get('last_name', '').upper()} {pt.get('first_name', '')}".strip(),
                         "ended": c["ended"]})
    if not request.query_params.get("patient"):
        for q in sorted((HIST_DIR / f"{x}.jsonl" for x in legacy), key=lambda q: q.stat().st_mtime, reverse=True):
            sessions.append({"id": q.stem, "n": len(_read_session(q.stem)), "legacy": True,
                             "updated": time.strftime("%Y-%m-%d %H:%M", time.localtime(q.stat().st_mtime))})
    return JSONResponse({"session": sid, "items": _read_session(sid) if allowed else [], "sessions": sessions})


async def history_purge(request: Request):
    """Politique de conservation, limitée aux consultations du médecin connecté :
    supprime celles de plus de `days` jours (all=true : toutes)."""
    u = _doctor(request)
    if not u:
        return _unauth()
    body = await request.json()
    days = body.get("days")
    removed = []
    for c in CLINIC.consultations(u):
        q = HIST_DIR / f"{c['id']}.jsonl"
        age = time.time() - (q.stat().st_mtime if q.exists() else time.mktime(time.strptime(c["started"], "%Y-%m-%d %H:%M:%S")))
        if body.get("all") or (isinstance(days, (int, float)) and days > 0 and age > days * 86400):
            if q.exists():
                q.unlink()
            removed.append(c["id"])
    CLINIC.forget(u, removed)
    return JSONResponse({"ok": True, "removed": removed})


app = Starlette(routes=[
    Route("/", index),
    Route("/api/status", status),
    Route("/api/recognize", recognize_clip, methods=["POST"]),
    Route("/api/fingerspell", fingerspell_clip, methods=["POST"]),
    Route("/api/gloss2en", gloss2en, methods=["POST"]),
    Route("/api/en2asl", en2asl, methods=["POST"]),
    Route("/api/ai/asl2en", ai_asl2en, methods=["POST"]),
    Route("/api/ai/en2asl", ai_en2asl, methods=["POST"]),
    Route("/api/sign/{gloss}", sign_motion),
    Route("/api/auth/register", auth_register, methods=["POST"]),
    Route("/api/auth/login", auth_login, methods=["POST"]),
    Route("/api/auth/logout", auth_logout, methods=["POST"]),
    Route("/api/auth/me", auth_me),
    Route("/api/patients", patients, methods=["GET", "POST"]),
    Route("/api/consultations", consultations, methods=["GET", "POST"]),
    Route("/api/consultations/end", consultation_end, methods=["POST"]),
    Route("/api/history", history, methods=["GET", "POST", "DELETE"]),
    Route("/api/history/purge", history_purge, methods=["POST"]),
    WebSocketRoute("/ws/stream", stream),
    Mount("/static", StaticFiles(directory=STATIC), name="static"),
])


class SelectiveGZip:
    """GZip sauf pour les modèles 3D (.glb/.vrm) : leur compression à la volée coûtait ~10 s."""

    def __init__(self, app):
        self.plain, self.gz = app, GZipMiddleware(app, minimum_size=1000)

    async def __call__(self, scope, receive, send):
        path = scope.get("path", "") if scope["type"] == "http" else ""
        await (self.plain if path.endswith((".glb", ".vrm")) else self.gz)(scope, receive, send)


app.add_middleware(SelectiveGZip)


class NoCacheUI:
    """Interface (HTML/JS/CSS) toujours revalidée : une mise à jour est vue au prochain chargement.
    Les gros fichiers (bibliothèques, avatar.vrm) gardent le cache normal."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        path = scope.get("path", "") if scope["type"] == "http" else ""
        ui = path == "/" or (path.startswith("/static/") and not path.startswith("/static/vendor/"))

        async def send2(msg):
            if ui and msg["type"] == "http.response.start":
                msg.setdefault("headers", []).append((b"cache-control", b"no-cache"))
            await send(msg)
        await self.app(scope, receive, send2 if ui else send)


app.add_middleware(NoCacheUI)
