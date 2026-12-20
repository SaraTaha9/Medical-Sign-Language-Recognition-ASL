/* Rendu 3D d'un avatar humain VRM piloté par les landmarks RÉELS des signes.
 *
 * Chaîne : landmarks Holistic enregistrés (543 points) -> correction du rapport largeur/hauteur
 *   -> kalidokit (Pose / Hand / Face) -> rotations des os normalisés three-vrm
 *   (bras, poignets, 3 phalanges x 5 doigts x 2 mains, cou) + expressions (clignement,
 *   bouche, sourcils).
 *
 * Il s'active si webapp/static/vendor/avatar.vrm existe, sinon l'avatar squelette 2.5D reste affiché.
 * La lecture (index, temps, vitesse) reste gérée par SignAvatar (avatar.js) : ce module ne fait
 * que dessiner la frame courante. Aucune pose n'est inventée ; un bras absent de l'enregistrement
 * revient à la pose de repos (comportement de kalidokit pour les membres hors champ).
 */
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { VRMLoaderPlugin, VRMUtils } from '/static/vendor/three-vrm.module.js';
import * as Kalidokit from '/static/vendor/kalidokit.es.js';

const VRM_URL = '/static/vendor/avatar.vrm';
const F = 0, LH = 468, P = 489, RH = 522;
const POSE_SWAP = [[1,4],[2,5],[3,6],[7,8],[9,10],[11,12],[13,14],[15,16],[17,18],[19,20],[21,22],[23,24],[25,26],[27,28],[29,30],[31,32]];
const FINGERS = ['Thumb', 'Index', 'Middle', 'Ring', 'Little'];
const JOINTS = ['Proximal', 'Intermediate', 'Distal'];

// Noms kalidokit (VRM 0.x) -> noms des os normalisés three-vrm v2 (VRM 1.0)
function boneName(k) {
  const m = k.match(/^(Left|Right)Thumb(Proximal|Intermediate|Distal)$/);
  if (m) return m[1].toLowerCase() + 'Thumb' + ({ Proximal: 'Metacarpal', Intermediate: 'Proximal', Distal: 'Distal' })[m[2]];
  return k[0].toLowerCase() + k.slice(1);
}

async function exists(url) {
  // le serveur indique si avatar.vrm est présent : évite une requête 404 à chaque chargement
  try { const st = await (await fetch('/api/status')).json(); return !!st.avatar_vrm && !st.avatar_human; } catch { return false; }
}

class VRMRenderer {
  constructor(wrap, vrm, isVRM0) {
    this.vrm = vrm; this.isVRM0 = isVRM0; this.yaw = 0;
    this.canvas = document.createElement('canvas'); this.canvas.className = 'vrm-canvas';
    wrap.prepend(this.canvas);
    const w = wrap.clientWidth || 640, h = Math.round(w * 0.875);
    this.renderer = new THREE.WebGLRenderer({ canvas: this.canvas, antialias: true, alpha: true });
    this.renderer.setPixelRatio(window.devicePixelRatio); this.renderer.setSize(w, h);
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(30, w / h, 0.1, 20);
    const light = new THREE.DirectionalLight(0xffffff, Math.PI); light.position.set(1, 1.5, 2);
    this.scene.add(light, new THREE.AmbientLight(0xffffff, 0.6));
    this.scene.add(vrm.scene);
    this.baseYaw = isVRM0 ? Math.PI : 0;
    vrm.scene.rotation.y = this.baseYaw;
    vrm.scene.updateMatrixWorld(true);
    const head = vrm.humanoid.getNormalizedBoneNode('head');
    const hp = new THREE.Vector3(); head.getWorldPosition(hp);
    this.camera.position.set(0, hp.y - 0.12, 1.35);
    this.camera.lookAt(0, hp.y - 0.22, 0);
    this.clock = new THREE.Clock();
    this._restPose();
    const loop = () => {
      const dt = this.clock.getDelta();
      this.vrm.scene.rotation.y = this.baseYaw + this.yaw;
      this.vrm.update(dt);
      this.renderer.render(this.scene, this.camera);
      requestAnimationFrame(loop);
    };
    loop();
    new ResizeObserver(() => {
      const W = wrap.clientWidth, H = Math.round(W * 0.875);
      this.renderer.setSize(W, H); this.camera.aspect = W / H; this.camera.updateProjectionMatrix();
    }).observe(wrap);
  }

  _restPose() {
    // bras le long du corps (pose de repos de kalidokit)
    this._rot('RightUpperArm', { x: 0, y: 0, z: -1.25 }, 1, 1);
    this._rot('LeftUpperArm', { x: 0, y: 0, z: 1.25 }, 1, 1);
  }

  _rot(name, r, damp = 1, lerp = 0.5) {
    if (!r) return;
    const node = this.vrm.humanoid.getNormalizedBoneNode(boneName(name));
    if (!node) return;
    let x = (r.x || 0) * damp, y = (r.y || 0) * damp, z = (r.z || 0) * damp;
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) return;
    if (!this.isVRM0) { x = -x; z = -z; } // repère VRM 1.0 (face +Z) vs repère kalidokit (VRM 0.x)
    const q = new THREE.Quaternion().setFromEuler(new THREE.Euler(x, y, z, r.rotationOrder || 'XYZ'));
    node.quaternion.slerp(q, lerp);
  }

  _expr(name, v) {
    const em = this.vrm.expressionManager;
    if (em && em.getExpression(name)) em.setValue(name, Math.max(0, Math.min(1, v || 0)));
  }

  /* fr : 543 points [x,y,z] ou null ; clip.aspect : largeur/hauteur de la vidéo d'origine */
  draw(fr, clip) {
    const asp = clip.aspect || 1;
    // Dé-miroir : kalidokit est conçu pour une vue « selfie » (avatar = miroir de l'utilisateur).
    // On inverse x et on échange gauche/droite pour que l'avatar signe avec la MÊME main que le signeur.
    const flip = (p) => (p ? { x: 1 - p[0], y: p[1], z: p[2] } : null);
    const pose = Array.from({ length: 33 }, (_, i) => flip(fr[P + i]));
    for (const [a, b] of POSE_SWAP) { const t = pose[a]; pose[a] = pose[b]; pose[b] = t; }
    const handL = Array.from({ length: 21 }, (_, i) => flip(fr[RH + i])); // ex-main droite -> gauche (vue miroir)
    const handR = Array.from({ length: 21 }, (_, i) => flip(fr[LH + i]));

    // --- buste et bras
    const sL = pose[11], sR = pose[12];
    if (sL && sR) {
      const sw = Math.hypot((sL.x - sR.x) * asp, sL.y - sR.y) || 0.2;
      const s = 0.35 / sw; // mètres par unité normalisée (largeur d'épaules ~ 35 cm)
      const hipsReal = pose[23] && pose[24];
      const hip = hipsReal ? { x: (pose[23].x + pose[24].x) / 2, y: (pose[23].y + pose[24].y) / 2 }
                           : { x: (sL.x + sR.x) / 2, y: (sL.y + sR.y) / 2 + 1.5 * sw }; // origine du repère seulement
      const p3 = pose.map((p) => (p ? { x: (p.x - hip.x) * asp * s, y: (p.y - hip.y) * s, z: p.z * asp * s, visibility: 0.99 }
                                    : { x: 0, y: 1, z: 0, visibility: 0 }));
      // un poignet sans coude n'est pas exploitable : membre considéré hors champ
      if (!pose[13]) p3[15].visibility = 0;
      if (!pose[14]) p3[16].visibility = 0;
      const p2 = pose.map((p) => (p ? { x: p.x, y: p.y, z: 0, visibility: 0.99 } : { x: 0.5, y: 1.2, z: 0, visibility: 0 }));
      if (!hipsReal) { p3[23] = { ...p3[23], visibility: 0 }; p3[24] = { ...p3[24], visibility: 0 }; }
      let rig = null;
      try { rig = Kalidokit.Pose.solve(p3, p2, { runtime: 'mediapipe', enableLegs: false }); } catch (e) { rig = null; }
      if (rig) {
        if (hipsReal) { this._rot('Hips', rig.Hips.rotation, 0.7); this._rot('Chest', rig.Spine, 0.25); this._rot('Spine', rig.Spine, 0.45); }
        this._rot('RightUpperArm', rig.RightUpperArm, 1);
        this._rot('RightLowerArm', rig.RightLowerArm, 1);
        this._rot('LeftUpperArm', rig.LeftUpperArm, 1);
        this._rot('LeftLowerArm', rig.LeftLowerArm, 1);
        this._hand('Left', handL, rig.LeftHand, asp);
        this._hand('Right', handR, rig.RightHand, asp);
      }
    }
    this._face(fr, asp);
  }

  _hand(side, pts, poseHand, asp) {
    if (pts.some((p) => !p)) return; // main non détectée sur cette frame
    const lm = pts.map((p) => ({ x: p.x * asp, y: p.y, z: p.z * asp }));
    let h;
    try { h = Kalidokit.Hand.solve(lm, side); } catch (e) { return; }
    if (!h) return;
    this._rot(side + 'Hand', { x: h[side + 'Wrist'].x, y: h[side + 'Wrist'].y, z: poseHand ? poseHand.z : h[side + 'Wrist'].z }, 1, 0.6);
    for (const f of FINGERS) for (const j of JOINTS) this._rot(side + f + j, h[side + f + j], 1, 0.6);
  }

  _face(fr, asp) {
    if (!fr[F + 10] || !fr[F + 152]) return;
    const lm = [];
    for (let i = 0; i < 468; i++) { const p = fr[F + i]; lm.push(p ? { x: 1 - p[0], y: p[1], z: p[2] } : { x: 0.5, y: 0.5, z: 0 }); }
    // Points d'iris (468-477) absents des données : placés au centre de chaque œil -> regard neutre,
    // ce qui permet à kalidokit de calculer clignements et sourcils à partir des VRAIS points.
    const center = (ids) => { const v = ids.map((i) => lm[i]); return { x: v.reduce((a, b) => a + b.x, 0) / v.length, y: v.reduce((a, b) => a + b.y, 0) / v.length, z: v.reduce((a, b) => a + b.z, 0) / v.length }; };
    const cL = center([33, 133, 159, 145]), cR = center([362, 263, 386, 374]);
    for (let i = 0; i < 5; i++) lm.push({ ...cL });
    for (let i = 0; i < 5; i++) lm.push({ ...cR });
    let f;
    try { f = Kalidokit.Face.solve(lm, { runtime: 'mediapipe', imageSize: { width: 1000 * asp, height: 1000 }, smoothBlink: false }); } catch (e) { return; }
    if (!f) return;
    this._rot('Neck', { x: f.head.x, y: f.head.y, z: f.head.z }, 0.7, 0.5);
    const blink = Math.max(0, Math.min(1, 1 - (f.eye.l + f.eye.r) / 2));
    this._expr('blink', blink);
    this._expr('aa', f.mouth.shape.A); this._expr('ih', f.mouth.shape.I); this._expr('ee', f.mouth.shape.E);
    this._expr('oh', f.mouth.shape.O); this._expr('ou', f.mouth.shape.U);
    // Sourcils levés (questions oui/non en ASL) : pas d'expression VRM dédiée -> « surprised » partiel.
    this._expr('surprised', 0.8 * f.brow);
  }
}

async function init() {
  if (!(await exists(VRM_URL))) return; // pas de modèle fourni : on garde l'avatar squelette
  const wait = () => new Promise((res) => { const t = setInterval(() => { if (window.aslAvatar) { clearInterval(t); res(window.aslAvatar); } }, 100); });
  const player = await wait();
  const loader = new GLTFLoader(); loader.register((parser) => new VRMLoaderPlugin(parser));
  let gltf;
  try { gltf = await loader.loadAsync(VRM_URL); } catch (e) { console.error('Chargement VRM impossible', e); return; }
  const vrm = gltf.userData.vrm;
  VRMUtils.removeUnnecessaryVertices(gltf.scene);
  VRMUtils.removeUnnecessaryJoints(gltf.scene);
  const isVRM0 = vrm.meta?.metaVersion === '0';
  const wrap = document.querySelector('.avatar-wrap');
  const r = new VRMRenderer(wrap, vrm, isVRM0);
  player.renderer = r;
  player.c.style.display = 'none';
  const yawInput = document.getElementById('yaw');
  r.yaw = (+yawInput.value * Math.PI) / 180;
  yawInput.addEventListener('input', () => { r.yaw = (+yawInput.value * Math.PI) / 180; });
  const meta = vrm.meta || {};
  document.getElementById('avatarModelInfo').textContent =
    `Avatar VRM ${isVRM0 ? '0.x' : '1.0'} : ${meta.name || meta.title || 'sans nom'} · auteur ${(meta.authors || [meta.author]).filter(Boolean).join(', ') || 'inconnu'} · licence ${meta.licenseUrl || meta.licenseName || 'voir le fichier'}`;
  player._render();
}
init();
