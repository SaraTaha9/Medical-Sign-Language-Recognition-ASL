/* Avatar humain réaliste (Microsoft Rocketbox, licence MIT) piloté par les landmarks RÉELS des signes.
 *
 * Principe (reciblage par directions, indépendant du squelette) :
 *  - chaque os suivi (bras, avant-bras, main, 3 phalanges x 5 doigts, buste, cou, tête) est tourné
 *    pour que sa direction de repos s'aligne sur la direction du segment correspondant dans
 *    l'enregistrement MediaPipe Holistic (épaule->coude, coude->poignet, articulations des doigts) ;
 *  - la main reçoit une orientation complète (direction + normale de la paume) ;
 *  - le visage est animé par les blendshapes ARKit de l'avatar, calculées à partir des 468 points
 *    du visage (ouverture de la bouche, clignements, sourcils, sourire), relativement à l'expression
 *    neutre du clip pour ne pas copier la morphologie du signeur ;
 *  - lissage temporel : filtre gaussien léger sur les positions enregistrées (σ ≈ 1 image) +
 *    interpolation des rotations à l'affichage. Aucune pose n'est inventée : un membre absent de
 *    l'enregistrement revient à une pose de repos (bras le long du corps), signalée comme telle.
 * La lecture (index, temps, vitesse) reste gérée par SignAvatar (avatar.js).
 */
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const GLB_URL = '/static/vendor/avatar_human.glb';
const F = 0, LH = 468, P = 489, RH = 522;
const KZ = 0.25;            // le z de la pose Holistic est exagéré (voir avatar.js)
const TAU = 0.06;           // constante de temps du lissage des rotations (s)
const key = (s) => s.replace(/[^a-z0-9]/gi, '').toLowerCase();
const V = (a) => new THREE.Vector3(a[0], a[1], a[2]);
const clamp01 = (x) => Math.max(0, Math.min(1, x));

/* ---------- landmarks -> espace du personnage (X = gauche du signeur, Y haut, Z vers la caméra) */
function toModel(fr, asp, cx, cy) {
  const out = new Array(543).fill(null);
  const a = fr[P + 11], b = fr[P + 12];
  const zc = a && b ? (a[2] + b[2]) / 2 : 0;
  const pz = (i) => (fr[P + i] ? (fr[P + i][2] - zc) * KZ : 0);
  const put = (k, x, y, z) => { out[k] = [(x - cx) * asp, -(y - cy), -z * asp]; };
  for (let i = 0; i < 33; i++) {
    const p = fr[P + i]; if (!p) continue;
    if ((i >= 13 && i <= 22) && p[1] > 1.0) continue;     // coude/poignet/main de pose hors du cadre : non fiable
    put(P + i, p[0], p[1], (p[2] - zc) * KZ);
  }
  const rel = (base, n, refIdx, poseIdx) => {
    const r = fr[base + refIdx]; if (!r) return;
    for (let k = 0; k < n; k++) { const p = fr[base + k]; if (p) put(base + k, p[0], p[1], p[2] - r[2] + pz(poseIdx)); }
  };
  rel(F, 468, 1, 0); rel(LH, 21, 0, 15); rel(RH, 21, 0, 16);
  return out;
}

/* ---------- lissage gaussien d'un clip (positions présentes uniquement) */
function smoothClip(filled, sigma = 1.0) {
  const n = filled.length, R = Math.ceil(sigma * 2.5);
  const w = Array.from({ length: 2 * R + 1 }, (_, i) => Math.exp(-((i - R) ** 2) / (2 * sigma * sigma)));
  return filled.map((fr, t) => fr.map((p, k) => {
    if (!p) return null;
    let sx = 0, sy = 0, sz = 0, sw = 0;
    for (let d = -R; d <= R; d++) {
      const q = filled[Math.min(n - 1, Math.max(0, t + d))][k]; if (!q) continue;
      const ww = w[d + R]; sx += q[0] * ww; sy += q[1] * ww; sz += q[2] * ww; sw += ww;
    }
    return [sx / sw, sy / sw, sz / sw];
  }));
}

/* ---------- caractéristiques faciales -> blendshapes ARKit */
function faceFeatures(m) {
  const d = (i, j) => (m[F + i] && m[F + j] ? V(m[F + i]).distanceTo(V(m[F + j])) : NaN);
  const H = d(10, 152), W = d(234, 454);
  return {
    mouth: d(13, 14) / H,
    eyeR: d(159, 145) / d(33, 133), eyeL: d(386, 374) / d(362, 263),
    brow: (d(105, 159) + d(334, 386)) / 2 / H,
    width: d(61, 291) / W,
  };
}
function headBasis(m) {
  const g = (i) => (m[F + i] ? V(m[F + i]) : null);
  const fr = g(234), fl = g(454), ch = g(152), fh = g(10);
  if (!fr || !fl || !ch || !fh) return null;
  const x = fl.sub(fr).normalize(), up = fh.sub(ch);
  const z = new THREE.Vector3().crossVectors(x, up).normalize(), y = new THREE.Vector3().crossVectors(z, x);
  return new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(x, y, z));
}
const median = (a) => { const s = a.filter((x) => isFinite(x)).sort((x, y) => x - y); return s.length ? s[Math.floor(s.length / 2)] : NaN; };

class HumanRenderer {
  constructor(wrap, gltf, player) {
    this.player = player; this.yaw = 0; this.cache = new WeakMap(); this.target = null;
    this.canvas = document.createElement('canvas'); this.canvas.className = 'vrm-canvas';
    wrap.prepend(this.canvas);
    const w = wrap.clientWidth || 640, h = Math.round(w * 0.875);
    const r = this.renderer = new THREE.WebGLRenderer({ canvas: this.canvas, antialias: true, alpha: true });
    r.setPixelRatio(Math.min(2, window.devicePixelRatio)); r.setSize(w, h);
    r.outputColorSpace = THREE.SRGBColorSpace; r.toneMapping = THREE.ACESFilmicToneMapping; r.toneMappingExposure = 1.05;
    this.scene = new THREE.Scene();
    this.scene.add(new THREE.HemisphereLight(0xf4f1ec, 0x6b7380, 1.6));
    const key1 = new THREE.DirectionalLight(0xffffff, 2.2); key1.position.set(1.2, 2.2, 2.5);
    const fill = new THREE.DirectionalLight(0xdfe8ff, 0.9); fill.position.set(-2, 1.2, 1.5);
    const rim = new THREE.DirectionalLight(0xffffff, 0.8); rim.position.set(0, 2, -2);
    this.scene.add(key1, fill, rim);

    this.pivot = new THREE.Group(); this.scene.add(this.pivot);
    this.model = gltf.scene; this.pivot.add(this.model);
    this.model.traverse((o) => {
      if (o.isMesh) {
        o.frustumCulled = false;
        const mats = Array.isArray(o.material) ? o.material : [o.material];
        for (const mt of mats) {
          if (/opacity/i.test(mt.name)) { mt.transparent = false; mt.alphaTest = 0.4; mt.depthWrite = true; mt.side = THREE.DoubleSide; }
          if (mt.roughness !== undefined) mt.roughness = Math.max(mt.roughness, 0.55);
        }
        if (o.morphTargetDictionary && !this.face) this.face = o;
      }
    });
    this.bones = {};
    this.model.traverse((o) => { if (o.isBone || o.type === 'Bone' || /bip01/i.test(o.name)) this.bones[key(o.name)] = o; });
    const B = (n) => this.bones[key('Bip01 ' + n)];
    this.B = B;

    // Orientation : le personnage doit faire face à la caméra (+Z) avec sa gauche en +X.
    this.model.updateMatrixWorld(true);
    const pL = new THREE.Vector3(), pR = new THREE.Vector3();
    B('L UpperArm').getWorldPosition(pL); B('R UpperArm').getWorldPosition(pR);
    if (pL.x < pR.x) this.model.rotation.y = Math.PI;
    this.model.updateMatrixWorld(true);

    // Os pilotés, dans l'ordre parent -> enfant
    const S = ['L', 'R'];
    this.chain = ['Spine2', 'Neck', 'Head'];
    for (const s of S) {
      this.chain.push(`${s} UpperArm`, `${s} Forearm`, `${s} Hand`);
      for (let f = 0; f < 5; f++) this.chain.push(`${s} Finger${f}`, `${s} Finger${f}1`, `${s} Finger${f}2`);
    }
    this.chain = this.chain.filter((n) => B(n));
    // Données de repos (espace du pivot, sans lacet)
    this.rest = {};
    const wp = (n) => { const v = new THREE.Vector3(); B(n).getWorldPosition(v); return v; };
    const childOf = (n) => {
      const m = n.match(/^(L|R) (UpperArm|Forearm|Finger(\d)(\d?))$/); if (!m) return null;
      if (m[2] === 'UpperArm') return `${m[1]} Forearm`;
      if (m[2] === 'Forearm') return `${m[1]} Hand`;
      const f = m[3], j = m[4] === '' ? 0 : +m[4];
      return j < 2 ? `${m[1]} Finger${f}${j + 1}` : null;
    };
    for (const n of this.chain) {
      const q = new THREE.Quaternion(); B(n).getWorldQuaternion(q);
      const c = childOf(n); let dir = null;
      if (c && B(c)) dir = wp(c).sub(wp(n)).normalize();
      this.rest[n] = { world: q, local: B(n).quaternion.clone(), dir };
    }
    // dernière phalange : prolonge la direction de la phalange précédente
    for (const n of this.chain) if (/Finger\d2$/.test(n)) {
      const prev = n.slice(0, -1) + '1';
      this.rest[n].dir = wp(n).sub(wp(prev)).normalize();
    }
    // repère de repos de chaque main (direction vers le majeur, normale de la paume)
    // géométrie des bras au repos (cinématique inverse)
    this.arm = {};
    for (const s of S) {
      const sh = wp(`${s} UpperArm`), el = wp(`${s} Forearm`), ha = wp(`${s} Hand`);
      this.arm[s] = { S: sh, l1: el.distanceTo(sh), l2: ha.distanceTo(el) };
    }
    this.shoulderW = this.arm.L.S.distanceTo(this.arm.R.S);
    // repères du visage de l'avatar (placement des mains près de la tête)
    const eL = B('LEye') ? wp('LEye') : null, eR = B('REye') ? wp('REye') : null;
    this.faceRef = eL && eR && B('MNose') ? { nose: wp('MNose'), eyeD: eL.distanceTo(eR) } : null;
    this.handRest = {};
    for (const s of S) {
      const h = wp(`${s} Hand`), mid = wp(`${s} Finger2`), idx = wp(`${s} Finger1`), pin = wp(`${s} Finger4`);
      this.handRest[s] = this._basis(mid.sub(h), idx.sub(pin));
    }
    this.current = {}; for (const n of this.chain) this.current[n] = this.rest[n].local.clone();
    this.morph = {}; this.morphCur = {};

    // Caméra : buste + espace de signation
    const head = wp('Head');
    this.camera = new THREE.PerspectiveCamera(28, w / h, 0.05, 20);
    const mid = this.arm.L.S.clone().add(this.arm.R.S).multiplyScalar(0.5);
    this.camera.position.set(mid.x, head.y - 0.2, mid.z + 2.1);
    this.camera.lookAt(mid.x, head.y - 0.3, mid.z);
    this.clock = new THREE.Clock();
    const loop = () => { this._update(Math.min(0.1, this.clock.getDelta())); requestAnimationFrame(loop); };
    loop();
    new ResizeObserver(() => {
      const W = wrap.clientWidth, Hh = Math.round(W * 0.875);
      this.renderer.setSize(W, Hh); this.camera.aspect = W / Hh; this.camera.updateProjectionMatrix();
    }).observe(wrap);
  }

  _basis(fwd, side) {
    const x = fwd.clone().normalize();
    const z = new THREE.Vector3().crossVectors(x, side).normalize();
    const y = new THREE.Vector3().crossVectors(z, x).normalize();
    return new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(x, y, z));
  }

  /* ---------- appelé par SignAvatar : met à jour la cible (positions lissées à l'instant courant) */
  draw(_raw, clip) {
    if (!clip) { this.target = null; return; }
    let c = this.cache.get(clip);
    if (!c) {
      const sm = smoothClip(clip.filled, 1.0);
      const asp = clip.aspect || 1, cx = clip.center[0], cy = clip.center[1];
      const frames = sm.map((fr) => toModel(fr, asp, cx, cy));
      const feats = frames.map(faceFeatures);
      const base = {}; for (const k of ['mouth', 'eyeR', 'eyeL', 'brow', 'width']) base[k] = median(feats.map((f) => f[k]));
      // Orientation de la tête : dans le maillage MediaPipe, l'axe menton->front penche en arrière
      // même pour un visage de face. On l'exprime donc relativement à la posture moyenne du clip
      // (hochements et inclinaisons conservés, biais du maillage supprimé).
      const headQ = frames.map(headBasis);
      const ok = headQ.filter(Boolean);
      let headBase = null;
      if (ok.length) {
        const acc = new THREE.Vector4();
        for (const q of ok) { const sgn = q.w < 0 ? -1 : 1; acc.x += q.x * sgn; acc.y += q.y * sgn; acc.z += q.z * sgn; acc.w += q.w * sgn; }
        headBase = new THREE.Quaternion(acc.x, acc.y, acc.z, acc.w).normalize().invert();
      }
      c = { frames, feats, base, headQ, headBase }; this.cache.set(clip, c);
    }
    const n = c.frames.length, t = Math.min(this.player.t, n - 1);
    const i0 = Math.floor(t), i1 = Math.min(i0 + 1, n - 1), a = t - i0;
    const A = c.frames[i0], Bf = c.frames[i1];
    this.target = A.map((p, k) => { const q = Bf[k]; if (!p || !q) return p || q; return [p[0] + (q[0] - p[0]) * a, p[1] + (q[1] - p[1]) * a, p[2] + (q[2] - p[2]) * a]; });
    this._faceTargets(c.feats[i0], c.base);
    const h0 = c.headQ[i0], h1 = c.headQ[i1];
    this.headTarget = h0 && h1 && c.headBase ? h0.clone().slerp(h1, a).multiply(c.headBase) : null;
  }

  _faceTargets(f, b) {
    const m = {};
    if (f && isFinite(f.mouth)) {
      m.AK_25_JawOpen = clamp01((f.mouth - Math.max(0.01, b.mouth * 0.8)) / 0.12);
      const bl = (r, r0) => clamp01((0.75 * r0 - r) / (0.5 * r0));
      m.AK_10_EyeBlinkRight = bl(f.eyeR, b.eyeR); m.AK_09_EyeBlinkLeft = bl(f.eyeL, b.eyeL);
      const br = (f.brow - b.brow) / b.brow;
      m.AK_03_BrowInnerUp = clamp01(br * 4); m.AK_04_BrowOuterUpLeft = m.AK_05_BrowOuterUpRight = clamp01(br * 3);
      m.AK_01_BrowDownLeft = m.AK_02_BrowDownRight = clamp01(-br * 4);
      const wd = (f.width - b.width) / b.width;
      m.AK_44_MouthSmileLeft = m.AK_45_MouthSmileRight = clamp01(wd * 5);
      m.AK_38_MouthPucker = clamp01(-wd * 5);
    }
    this.morph = m;
  }

  /* ---------- boucle d'affichage : calcule les rotations cibles et les lisse */
  _update(dt) {
    this.pivot.rotation.y = this.yaw;
    this.pivot.updateMatrixWorld(true);
    const alpha = 1 - Math.exp(-dt / TAU);
    const pq = new THREE.Quaternion(); this.pivot.getWorldQuaternion(pq);
    const goal = this._goals(this.target);
    const tmp = new THREE.Quaternion(), parentQ = new THREE.Quaternion();
    for (const n of this.chain) {
      const bone = this.B(n);
      let local;
      if (goal[n]) {
        const world = pq.clone().multiply(goal[n]);          // repère pivot -> monde
        bone.parent.getWorldQuaternion(parentQ);
        local = parentQ.invert().multiply(world);
      } else local = this.rest[n].local;
      tmp.copy(this.current[n]).slerp(local, alpha);
      this.current[n].copy(tmp); bone.quaternion.copy(tmp);
      bone.updateMatrixWorld(true);
    }
    if (this.face) {
      const dict = this.face.morphTargetDictionary, inf = this.face.morphTargetInfluences;
      for (const k of Object.keys({ ...this.morphCur, ...this.morph })) {
        const cur = this.morphCur[k] || 0, tg = this.morph[k] || 0, v = cur + (tg - cur) * alpha;
        this.morphCur[k] = v; if (dict[k] !== undefined) inf[dict[k]] = v;
      }
    }
    this.renderer.render(this.scene, this.camera);
  }

  /* rotations cibles (repère du pivot) à partir des positions enregistrées */
  _goals(m) {
    const g = {}; if (!m) { this._idleArms(g); return g; }
    const pos = (k) => (m[k] ? V(m[k]) : null);
    const aim = (n, from, to) => {
      if (!from || !to || !this.rest[n]?.dir) return;
      const d = to.clone().sub(from); if (d.lengthSq() < 1e-10) return;
      const q = new THREE.Quaternion().setFromUnitVectors(this.rest[n].dir, d.normalize());
      g[n] = q.multiply(this.rest[n].world.clone());
    };
    const cap = (q, maxRad) => { const ang = 2 * Math.acos(Math.min(1, Math.abs(q.w))); if (ang > maxRad) q.slerpQuaternions(new THREE.Quaternion(), q, maxRad / ang); return q; };
    // buste : orientation de la ligne des épaules (limité à 25°)
    const sL = pos(P + 11), sR = pos(P + 12);
    if (sL && sR) {
      const v = sL.clone().sub(sR); v.z *= 0.3;            // z de pose peu fiable : rotation du buste atténuée
      const q = cap(new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(1, 0, 0), v.normalize()), 0.35);
      g['Spine2'] = q.multiply(this.rest['Spine2'].world.clone());
    }
    // tête : orientation relative à la posture moyenne du clip (voir draw), répartie cou/tête
    if (this.headTarget) {
      const qh = cap(this.headTarget.clone(), 0.7);
      const qn = new THREE.Quaternion().slerp(qh, 0.4);
      if (this.rest['Neck']) g['Neck'] = qn.clone().multiply(this.rest['Neck'].world.clone());
      if (this.rest['Head']) g['Head'] = qh.clone().multiply(this.rest['Head'].world.clone());
    }
    // bras et mains
    for (const [s, sh, el, wr, base] of [['L', 11, 13, 15, LH], ['R', 12, 14, 16, RH]]) {
      const S = pos(P + sh), E = pos(P + el), Wp = pos(P + wr), H0 = pos(base);
      const wrist = H0 || Wp;
      if (!S || !E || !wrist) { this._idleArm(g, s); continue; }   // bras hors champ -> repos
      // Cinématique inverse : position du poignet par rapport à l'épaule, mise à l'échelle de
      // l'avatar (largeur d'épaules), coude placé du même côté que chez le signeur.
      const oL = pos(P + 11), oR = pos(P + 12);
      const sw = oL && oR ? Math.hypot(oL.x - oR.x, oL.y - oR.y) : 0;
      if (sw > 1e-4) {
        const k = this.shoulderW / sw, A = this.arm[s];
        let T = A.S.clone().add(wrist.clone().sub(S).multiplyScalar(k));
        // près du visage, le point de contact compte : repère = nez, échelle = écart des yeux
        const nose = pos(F + 1) || pos(P + 0);
        const eR = pos(F + 33), eR2 = pos(F + 133), eL = pos(F + 362), eL2 = pos(F + 263);
        if (this.faceRef && nose && eR && eR2 && eL && eL2) {
          const cR = eR.clone().add(eR2).multiplyScalar(0.5), cL = eL.clone().add(eL2).multiplyScalar(0.5);
          const ed = Math.hypot(cL.x - cR.x, cL.y - cR.y);
          if (ed > 1e-4) {
            const off = wrist.clone().sub(nose), dn = Math.hypot(off.x, off.y) / ed;
            const w = clamp01((5.5 - dn) / 3);                // < 2,5 écarts d'yeux : repère visage
            if (w > 0) {
              const Tf = this.faceRef.nose.clone().add(off.multiplyScalar(this.faceRef.eyeD / ed));
              T = T.lerp(Tf, w);
            }
          }
        }
        let d = T.distanceTo(A.S); const dir = T.clone().sub(A.S).normalize();
        d = Math.min(Math.max(d, Math.abs(A.l1 - A.l2) + 1e-3), (A.l1 + A.l2) * 0.999);
        const a = (A.l1 * A.l1 - A.l2 * A.l2 + d * d) / (2 * d), h = Math.sqrt(Math.max(0, A.l1 * A.l1 - a * a));
        const pole = E.clone().sub(S.clone().add(wrist).multiplyScalar(0.5));
        pole.sub(dir.clone().multiplyScalar(pole.dot(dir)));
        if (pole.lengthSq() < 1e-8) pole.set(s === 'L' ? 1 : -1, -0.3, -0.2).sub(dir.clone().multiplyScalar(dir.x));
        pole.normalize();
        const Eav = A.S.clone().add(dir.clone().multiplyScalar(a)).add(pole.multiplyScalar(h));
        const Tav = A.S.clone().add(dir.clone().multiplyScalar(d));
        aim(`${s} UpperArm`, A.S, Eav); aim(`${s} Forearm`, Eav, Tav);
      } else { aim(`${s} UpperArm`, S, E); aim(`${s} Forearm`, E, wrist); }
      if (!H0) continue;                                     // main non détectée : main au repos
      const mid = pos(base + 9), idx = pos(base + 5), pin = pos(base + 17);
      if (mid && idx && pin) {
        const tq = this._basis(mid.clone().sub(H0), idx.clone().sub(pin));
        const q = tq.multiply(this.handRest[s].clone().invert());
        g[`${s} Hand`] = q.multiply(this.rest[`${s} Hand`].world.clone());
      }
      const J = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]];
      for (let f = 0; f < 5; f++) {
        const [a, b, c, d] = J[f].map((k) => pos(base + k));
        aim(`${s} Finger${f}`, a, b); aim(`${s} Finger${f}1`, b, c); aim(`${s} Finger${f}2`, c, d);
      }
    }
    return g;
  }

  _idleArm(g, s) {
    const sx = s === 'L' ? 1 : -1;
    const up = new THREE.Vector3(0.10 * sx, -1, 0.04).normalize(), fo = new THREE.Vector3(0.06 * sx, -1, 0.22).normalize();
    for (const [n, d] of [[`${s} UpperArm`, up], [`${s} Forearm`, fo]]) {
      if (!this.rest[n]) continue;
      g[n] = new THREE.Quaternion().setFromUnitVectors(this.rest[n].dir, d).multiply(this.rest[n].world.clone());
    }
  }
  _idleArms(g) { this._idleArm(g, 'L'); this._idleArm(g, 'R'); }
}

async function init() {
  let st; try { st = await (await fetch('/api/status')).json(); } catch { return; }
  if (!st.avatar_human) return;
  const wait = () => new Promise((res) => { const t = setInterval(() => { if (window.aslAvatar) { clearInterval(t); res(window.aslAvatar); } }, 100); });
  const player = await wait();
  let gltf;
  try { gltf = await new GLTFLoader().loadAsync(GLB_URL); } catch (e) { console.error('Chargement de l\'avatar humain impossible', e); return; }
  const wrap = document.querySelector('.avatar-wrap');
  const r = new HumanRenderer(wrap, gltf, player);
  window.aslHuman = r;
  player.renderer = r;
  player.c.style.display = 'none';
  const yawInput = document.getElementById('yaw');
  r.yaw = (+yawInput.value * Math.PI) / 180;
  yawInput.addEventListener('input', () => { r.yaw = (+yawInput.value * Math.PI) / 180; });
  document.getElementById('avatarModelInfo').textContent =
    'Avatar : Microsoft Rocketbox « Medical_Female_01 » (licence MIT) · animé par les landmarks réels du clip affiché ' +
    '(bras, mains, doigts, tête, expressions ARKit) ; membre absent de l\'enregistrement = pose de repos.';
  player._render();
}
init();
