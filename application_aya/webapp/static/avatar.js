/* Avatar signeur : rejoue des landmarks 3D RÉELS (MediaPipe Holistic, 543 points) en rendu 3D.
 * Disposition : face 0-467, left_hand 468-488, pose 489-521, right_hand 522-542.
 * Rendu canvas 2D avec projection perspective, rotation de la vue et ombrage en profondeur :
 * tête et expressions (sourcils, yeux, bouche), buste, bras et 2 x 21 articulations de main.
 * Aucune animation n'est générée : seules des frames enregistrées sont affichées (interpolées
 * linéairement entre deux frames voisines quand la vitesse est réduite).
 */
(function () {
  const F = 0, LH = 468, P = 489, RH = 522;
  const HAND = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],
                [9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
  const POSE = [[11,12],[11,13],[13,15],[12,14],[14,16],[11,23],[12,24],[23,24]];
  const FACE = {
    oval:[10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109,10],
    lipsOut:[61,146,91,181,84,17,314,405,321,375,291,409,270,269,267,0,37,39,40,185,61],
    lipsIn:[78,95,88,178,87,14,317,402,318,324,308,415,310,311,312,13,82,81,80,191,78],
    eyeL:[33,7,163,144,145,153,154,155,133,173,157,158,159,160,161,246,33],
    eyeR:[263,249,390,373,374,380,381,382,362,398,384,385,386,387,388,466,263],
    browL:[70,63,105,66,107], browR:[336,296,334,293,300], nose:[168,6,197,195,5,4]
  };

  class SignAvatar {
    constructor(canvas) {
      this.c = canvas; this.ctx = canvas.getContext('2d');
      this.clips = []; this.idx = 0; this.t = 0; this.playing = false; this.speed = 0.75;
      this.loop = false; this.yaw = -15 * Math.PI / 180; this.onchange = null; this.last = null;
      this.hold = 0;
      requestAnimationFrame(this._tick.bind(this));
      this._drawIdle();
    }
    setClips(clips) { this.clips = clips; this.idx = 0; this.t = 0; this.hold = 0; this._emit(); this._render(); }
    play() { if (this.clips.length) { this.playing = true; this.last = null; this._emit(); } }
    pause() { this.playing = false; this._emit(); }
    toggle() { this.playing ? this.pause() : this.play(); }
    next() { if (this.idx < this.clips.length - 1) { this.idx++; this.t = 0; this.hold = 0; this._emit(); this._render(); } }
    prev() { if (this.idx > 0) { this.idx--; this.t = 0; this.hold = 0; this._emit(); this._render(); } }
    goto(i) { if (i >= 0 && i < this.clips.length) { this.idx = i; this.t = 0; this.hold = 0; this._emit(); this._render(); } }
    current() { return this.clips[this.idx]; }
    _emit() { if (this.onchange) this.onchange(this); }

    _tick(now) {
      if (this.playing && this.clips.length) {
        const dt = this.last == null ? 0 : (now - this.last) / 1000;
        const clip = this.clips[this.idx];
        if (this.hold > 0) {
          this.hold -= dt;
          if (this.hold <= 0) {
            if (this.idx < this.clips.length - 1) { this.idx++; this.t = 0; this._emit(); }
            else if (this.loop) { this.idx = 0; this.t = 0; this._emit(); }
            else { this.playing = false; this.t = clip.frames.length - 1; this._emit(); }
          }
        } else {
          this.t += dt * clip.fps * this.speed;
          if (this.t >= clip.frames.length - 1) { this.t = clip.frames.length - 1; this.hold = 0.45; }
        }
        this._render();
      }
      this.last = now;
      requestAnimationFrame(this._tick.bind(this));
    }

    _frame() {
      const clip = this.clips[this.idx]; if (!clip) return null;
      const n = clip.frames.length, t = Math.min(this.t, n - 1);
      const i0 = Math.floor(t), i1 = Math.min(i0 + 1, n - 1), a = t - i0;
      const A = clip.filled[i0], B = clip.filled[i1];
      return A.map((p, k) => {
        const q = B[k];
        if (!p || !q) return p || q;
        return [p[0] + (q[0] - p[0]) * a, p[1] + (q[1] - p[1]) * a, p[2] + (q[2] - p[2]) * a];
      });
    }

    _project(pt, cx, cy, sc) {
      // repère : centre des épaules, y vers le bas ; rotation autour de l'axe vertical
      const a = this.clips[this.idx]?.aspect || 1;
      const x = (pt[0] - cx) * sc * a, y = (pt[1] - cy) * sc, z = pt[2] * sc * a;
      const cs = Math.cos(this.yaw), sn = Math.sin(this.yaw);
      const xr = x * cs + z * sn, zr = -x * sn + z * cs;
      const f = 900 / (900 + zr);
      return [this.c.width / 2 + xr * f, this.c.height * 0.52 + y * f, zr];
    }

    _render() {
      const raw = this._frame();
      if (this.renderer) { if (raw) this.renderer.draw(raw, this.clips[this.idx]); return; }
      if (!raw) { this._drawIdle(); return; }
      const clip = this.clips[this.idx];
      const ctx = this.ctx, W = this.c.width, H = this.c.height;
      ctx.clearRect(0, 0, W, H);
      const cx = clip.center[0], cy = clip.center[1], sc = (W * 0.24) / clip.shoulder;
      const fr = SignAvatar.depthAligned(raw);
      const pr = (p) => (p ? this._project(p, cx, cy, sc) : null);
      const pose = (i) => fr[P + i];
      const lh = fr.slice(LH, LH + 21), rh = fr.slice(RH, RH + 21);
      // --- buste : les hanches sont presque toujours hors champ dans ces vidéos -> tronc
      // dessiné des épaules jusqu'au bas du cadre, sans utiliser les points de hanche.
      const s11 = pr(pose(11)), s12 = pr(pose(12));
      if (s11 && s12) {
        const dx = s11[0] - s12[0], dy = s11[1] - s12[1];
        const bot = H + 20, taper = 0.08;
        ctx.fillStyle = '#2f6f8a';
        ctx.beginPath(); ctx.moveTo(s11[0], s11[1]); ctx.lineTo(s12[0], s12[1]);
        ctx.lineTo(s12[0] + dx * taper - dy * 0.0, bot); ctx.lineTo(s11[0] - dx * taper, bot); ctx.closePath(); ctx.fill();
        // cou : du milieu des épaules jusqu'au menton (visage) ou au nez (pose)
        const chin = pr(fr[F + 152]) || pr(pose(0));
        if (chin) {
          ctx.strokeStyle = '#e0b89a'; ctx.lineWidth = Math.hypot(dx, dy) * 0.22; ctx.lineCap = 'round';
          const mx = (s11[0] + s12[0]) / 2, my = (s11[1] + s12[1]) / 2;
          ctx.beginPath(); ctx.moveTo(mx, my); ctx.lineTo(chin[0], chin[1] - Math.hypot(dx, dy) * 0.08); ctx.stroke();
        }
      }
      // --- tête et expression
      this._face(fr, pr, sc);
      // --- bras (triés par profondeur)
      const limbs = [[11, 13, 15, lh, '#2a6680'], [12, 14, 16, rh, '#2a6680']];
      const items = limbs.map(([a, b, c, hand, col]) => {
        const pa = pr(pose(a)), pb = pr(pose(b));
        const hw = hand[0] ? pr(hand[0]) : pr(pose(c));
        const z = (pb ? pb[2] : 0) + (hw ? hw[2] : 0);
        return { pa, pb, hw, hand, col, z };
      }).sort((u, v) => v.z - u.z);
      for (const it of items) {
        ctx.lineCap = 'round';
        if (it.pa && it.pb) { ctx.strokeStyle = it.col; ctx.lineWidth = sc * 0.13; this._seg(it.pa, it.pb); }
        if (it.pb && it.hw) { ctx.strokeStyle = '#e8c3a5'; ctx.lineWidth = sc * 0.10; this._seg(it.pb, it.hw); }
        this._hand(it.hand.map(pr), sc);
      }
    }
    _seg(a, b) { const c = this.ctx; c.beginPath(); c.moveTo(a[0], a[1]); c.lineTo(b[0], b[1]); c.stroke(); }

    _hand(pts, sc) {
      if (!pts[0]) return;
      const ctx = this.ctx;
      const palm = [0, 1, 5, 9, 13, 17].map((i) => pts[i]).filter(Boolean);
      ctx.fillStyle = '#f0cdb0'; ctx.beginPath();
      palm.forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]))); ctx.closePath(); ctx.fill();
      const segs = HAND.map(([a, b]) => [pts[a], pts[b]]).filter(([a, b]) => a && b)
        .sort((u, v) => (v[0][2] + v[1][2]) - (u[0][2] + u[1][2]));
      for (const [a, b] of segs) {
        const depth = Math.max(-1, Math.min(1, (a[2] + b[2]) / (2 * sc * 0.15)));
        ctx.strokeStyle = depth < 0 ? '#c98f68' : '#e2ac86';
        ctx.lineWidth = Math.max(3, sc * 0.045); ctx.lineCap = 'round'; this._seg(a, b);
      }
      ctx.fillStyle = '#8a5a3c';
      for (const p of pts) if (p) { ctx.beginPath(); ctx.arc(p[0], p[1], Math.max(1.5, sc * 0.012), 0, 6.3); ctx.fill(); }
    }

    _face(fr, pr, sc) {
      const ctx = this.ctx;
      const path = (ids, close, fill, stroke, w) => {
        const pts = ids.map((i) => pr(fr[F + i])).filter(Boolean);
        if (pts.length < 3) return;
        ctx.beginPath(); pts.forEach((p, k) => (k ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])));
        if (close) ctx.closePath();
        if (fill) { ctx.fillStyle = fill; ctx.fill(); }
        if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = w; ctx.stroke(); }
      };
      if (!fr[F + 10]) {  // visage non détecté : tête neutre à partir de la pose
        const n = pr(fr[P + 0]); if (!n) return;
        ctx.fillStyle = '#f0cdb0'; ctx.beginPath(); ctx.ellipse(n[0], n[1], sc * 0.28, sc * 0.36, 0, 0, 6.3); ctx.fill();
        return;
      }
      path(FACE.oval, true, '#f0cdb0', '#d6a985', 2);
      path(FACE.browL, false, null, '#5a3b28', Math.max(2, sc * 0.03));
      path(FACE.browR, false, null, '#5a3b28', Math.max(2, sc * 0.03));
      path(FACE.eyeL, true, '#ffffff', '#3b2a20', 1.5);
      path(FACE.eyeR, true, '#ffffff', '#3b2a20', 1.5);
      path(FACE.nose, false, null, '#c99572', 2);
      path(FACE.lipsOut, true, '#c46a5f', '#9c4a40', 1.5);
      path(FACE.lipsIn, true, '#5a2320', null, 0);
    }

    _drawIdle() {
      const ctx = this.ctx; ctx.clearRect(0, 0, this.c.width, this.c.height);
      ctx.fillStyle = '#5b6876'; ctx.font = '16px Segoe UI'; ctx.textAlign = 'center';
      ctx.fillText('Saisissez une phrase puis « Traduire en ASL »', this.c.width / 2, this.c.height / 2);
    }
  }

  /* Prépare un clip : conversion des valeurs manquantes (-9) en null, comblement des trous
   * courts (≤ 6 frames) par la dernière position connue, centre et largeur des épaules. */
  SignAvatar.prepare = function (data) {
    const frames = data.frames.map((fr) => fr.map((p) => (p[0] < -5 ? null : p)));
    const filled = []; const lastSeen = new Array(543).fill(null); const age = new Array(543).fill(99);
    for (const fr of frames) {
      filled.push(fr.map((p, k) => {
        if (p) { lastSeen[k] = p; age[k] = 0; return p; }
        age[k]++; return age[k] <= 6 ? lastSeen[k] : null;
      }));
    }
    const sh = []; const ws = []; const asp = (data.meta && data.meta.aspect) || 1;
    for (const fr of filled) {
      const a = fr[P + 11], b = fr[P + 12];
      if (a && b) { sh.push([(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]); ws.push(Math.hypot((a[0] - b[0]) * asp, a[1] - b[1])); }
    }
    const med = (arr) => { const s = [...arr].sort((x, y) => x - y); return s.length ? s[Math.floor(s.length / 2)] : 0; };
    const center = sh.length ? [med(sh.map((v) => v[0])), med(sh.map((v) => v[1]))] : [0.5, 0.6];
    return { gloss: data.gloss, label: data.label, meta: data.meta, fps: data.fps || 30,
             frames, filled, center, shoulder: med(ws) || 0.25, aspect: asp };
  };

  /* Profondeurs cohérentes pour le rendu 2,5D. Dans le format Holistic/GISLR, le z de la pose est
   * fortement exagéré (nez ≈ -0,9 contre épaules ≈ -0,3) alors que le z du visage et des mains
   * est relatif à leur propre centre. On exprime tout par rapport au centre des épaules :
   * pose = (z - zc) × KZ ; visage ancré sur le nez de la pose ; mains ancrées sur les poignets.
   * Seul z est modifié : x et y (ce que montre la vue de face) restent les valeurs enregistrées. */
  const KZ = 0.25;
  SignAvatar.depthAligned = function (fr) {
    const out = fr.slice();
    const a = fr[P + 11], b = fr[P + 12];
    const zc = a && b ? (a[2] + b[2]) / 2 : 0;
    const pz = (i) => (fr[P + i] ? (fr[P + i][2] - zc) * KZ : 0);
    for (let i = 0; i < 33; i++) { const p = fr[P + i]; if (p) out[P + i] = [p[0], p[1], (p[2] - zc) * KZ]; }
    const ref = (base, n, refIdx, poseIdx) => {
      const r = fr[base + refIdx]; const z0 = pz(poseIdx);
      for (let k = 0; k < n; k++) {
        const p = fr[base + k]; if (p) out[base + k] = [p[0], p[1], (p[2] - (r ? r[2] : 0)) + z0];
      }
    };
    ref(F, 468, 1, 0);     // visage : point 1 (bout du nez) -> nez de la pose
    ref(LH, 21, 0, 15);    // main gauche : poignet -> poignet gauche de la pose
    ref(RH, 21, 0, 16);    // main droite : poignet -> poignet droit de la pose
    return out;
  };

  window.SignAvatar = SignAvatar;
})();
