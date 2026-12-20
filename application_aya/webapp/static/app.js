/* Logique de l'interface : caméra -> reconnaissance, phrase -> anglais + voix,
 * texte / micro -> glosses -> avatar, historique de consultation. */
(() => {
  const $ = (id) => document.getElementById(id);
  const state = {
    status: null, glosses: [], positions: [], ws: null, stream: null, capturing: false, recording: false,
    recFrames: [], recT: [], session: null, doctor: null, patient: null, consultation: null,
    history: [], waiting: false, sendTimer: null, lastLm: null,
  };
  function newSessionId() { return new Date().toISOString().slice(0, 19).replace(/[-:T]/g, '') + '-' + Math.random().toString(36).slice(2, 6); }
  const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

  // ------------------------------------------------------------------ statut / modèle
  async function loadStatus() {
    try {
      const r = await fetch('/api/status'); state.status = await r.json();
    } catch (e) { $('modelChip').textContent = 'Serveur injoignable'; $('modelChip').className = 'chip err'; return; }
    setupAi(state.status.llm);
    $('capSpell').disabled = !state.status.fingerspell;
    $('spellLbl').title = state.status.fingerspell ? `Modèle d'épellation : score test ${state.status.fingerspell.metrics?.test_greedy?.score?.toFixed(3) ?? '—'}` : (state.status.fingerspell_error || '');
    const m = state.status.model;
    if (!m) {
      $('modelChip').textContent = 'Modèle absent'; $('modelChip').className = 'chip err';
      $('aboutModel').innerHTML = `<p class="warn">${esc(state.status.model_error)}</p>`;
      return;
    }
    const f1 = m.metrics?.test?.all?.macro_f1;
    $('modelChip').textContent = `Modèle ${m.origin === 'kaggle' ? 'GPU Kaggle' : 'local provisoire'} · ${m.arch.toUpperCase()} · ${m.n_classes} signes` + (f1 != null ? ` · F1 test ${f1.toFixed(2)}` : '');
    $('modelChip').className = 'chip ' + (m.origin === 'kaggle' ? 'ok' : '');
    const fmt = (x) => (x == null ? '—' : (100 * x).toFixed(1) + ' %');
    const rows = ['all', 'gislr', 'medical'].map((k) => {
      const v = m.metrics?.validation?.[k], t = m.metrics?.test?.[k];
      if (!v && !t) return '';
      return `<tr><td>${k === 'all' ? 'Global' : k === 'gislr' ? 'Quotidien (GISLR)' : 'Médical'}</td><td>${fmt(v?.macro_f1)}</td><td>${fmt(t?.macro_f1)}</td><td>${fmt(t?.accuracy)}</td><td>${fmt(t?.top5_accuracy)}</td><td>${t?.n ?? '—'}</td></tr>`;
    }).join('');
    $('aboutModel').innerHTML = `<div class="kpis"><div><b>${m.n_classes}</b><span>signes</span></div><div><b>${fmt(f1)}</b><span>macro-F1 test</span></div><div><b>${esc(m.arch.toUpperCase())}</b><span>architecture</span></div></div>
      <p class="hint">Architecture retenue sur la meilleure macro-F1 de validation, entre LSTM, GRU, TCN et Transformer. Test sur des signeurs absents de l'entraînement.</p>
      <table><tr><th>Sous-ensemble</th><th>F1 val</th><th>F1 test</th><th>Acc. test</th><th>Top-5</th><th>n test</th></tr>${rows}</table>`;
    renderAboutExtra(m);
  }

  // ------------------------------------------------------------------ navigation (barre latérale, #page)
  const PAGES = ['dashboard', 'translate', 'vocab', 'history', 'settings', 'help'];
  // les deux sens de traduction sont sur la même page : #asl et #avatar y mènent et font défiler jusqu'au bon panneau
  const ANCHOR = { asl: 'panelPatient', avatar: 'panelDoctor' };
  function go(page) {
    const anchor = ANCHOR[page];
    if (anchor) page = 'translate';
    if (!PAGES.includes(page)) page = 'dashboard';
    if (location.hash !== '#' + page) history.replaceState(null, '', '#' + page);
    PAGES.forEach((p) => { $('page-' + p).hidden = p !== page; });
    document.querySelectorAll('.nav a').forEach((a) => a.classList.toggle('active', a.dataset.page === page));
    if (page === 'history') openHistory();
    if (page === 'dashboard') refreshHealth();
    window.scrollTo(0, 0);
    window.dispatchEvent(new Event('resize'));
    if (anchor && window.matchMedia('(max-width:1399px)').matches) $(anchor).scrollIntoView({ block: 'start' });
  }
  window.addEventListener('hashchange', () => go(location.hash.slice(1)));

  function renderAboutExtra(m) {
    const st = state.status, fs = st.fingerspell;
    const t = fs?.metrics?.test_greedy, v = fs?.metrics?.val_greedy;
    $('aboutSpell').innerHTML = fs
      ? `<div class="kpis"><div><b>${t.score.toFixed(3)}</b><span>score test</span></div><div><b>${(100 * t.cer).toFixed(1)} %</b><span>erreur / caractère</span></div><div><b>${t.n}</b><span>phrases test</span></div></div>
         <p class="hint">Modèle convolutions + attention (perte CTC) entraîné sur le dataset Google ASL Fingerspelling, testé sur des signeurs non vus. Validation : ${v ? v.score.toFixed(3) : '—'}. Score = (N − D) / N, D = distance de Levenshtein.</p>`
      : `<p class="hint">${esc(st.fingerspell_error || 'Modèle absent')}</p>`;
    $('aboutAi').innerHTML = st.llm?.available
      ? `<p><span class="dot on"></span> Active · <code>${esc(st.llm.model)}</code></p><p class="hint">Choisit l'interprétation la plus plausible parmi les candidats réellement reconnus, et reformule les phrases du médecin avec le vocabulaire signable. Le serveur rejette tout signe inventé.</p>`
      : `<p><span class="dot"></span> Inactive</p><p class="hint">${esc(st.llm?.reason || '')}. Sans clé, l'application traduit par règles locales.</p>`;
    const anim = new Set(st.avatar_signs);
    const all = [...new Set([...m.classes, ...st.avatar_signs])].sort((a, b) => a.localeCompare(b, 'en', { sensitivity: 'base' }));
    $('vocabList').innerHTML = all.map((g) => anim.has(g) ? `<button class="pill anim" data-g="${esc(g)}" title="Voir l'avatar signer">${esc(g)}</button>`
      : `<span class="pill" data-g="${esc(g)}">${esc(g)}</span>`).join('');
    $('vocabList').querySelectorAll('.pill.anim').forEach((b) => b.addEventListener('click', () => playSign(b.dataset.g)));
    const nAnim = st.avatar_signs.length, nReco = m.classes.length;
    $('vocabStats').textContent = `${nReco} signes reconnus par la caméra, ${nAnim} signes animés par l'avatar (${all.length} au total), plus l'épellation lettre par lettre`;
    renderVocabCats(new Set(m.classes), anim);
    refreshHealth();
  }
  $('vocabSearch').addEventListener('input', (e) => {
    const q = e.target.value.trim().toLowerCase();
    document.querySelectorAll('#vocabList .pill, #vocabCats .pill').forEach((el) => { el.hidden = q && !el.dataset.g.toLowerCase().includes(q); });
  });
  async function playSign(g) {
    go('avatar');
    const m = await (await fetch('/api/sign/' + encodeURIComponent(g))).json();
    if (!m.frames) return;
    $('glossLine').innerHTML = `<span class="g current" data-i="0">${esc(g.toUpperCase())}</span>`;
    $('origText').innerHTML = `<span class="hint">Signe isolé choisi dans le vocabulaire :</span> ${esc(m.label || g)}`;
    $('enWarn').innerHTML = ''; $('aiEn').innerHTML = '';
    avatar.setClips([SignAvatar.prepare(m)]); avatar.play(); setAnimState('ok', '1 signe prêt');
  }

  // ------------------------------------------------------------------ IA Claude
  const aiOn = () => $('aiOn').checked && !$('aiOn').disabled;
  function setupAi(llm) {
    const ok = !!llm?.available;
    $('aiOn').disabled = !ok;
    $('aiOn').checked = ok && localStorage.getItem('aslAi') !== '0';
    $('aiChip').title = ok ? `Traduction probabiliste par Claude (${llm.model}) via l'API Anthropic : les glosses et phrases sont envoyées à Anthropic.`
      : `IA Claude indisponible : ${llm?.reason || 'inconnue'}. Traduction par règles locales.`;
    syncAiChip();
  }
  function syncAiChip() { $('aiChip').className = 'toggle ' + ($('aiOn').disabled ? 'off' : aiOn() ? 'on' : ''); }
  $('aiOn').addEventListener('change', () => { localStorage.setItem('aslAi', $('aiOn').checked ? '1' : '0'); syncAiChip(); });
  const pct = (x) => (100 * x).toFixed(0) + ' %';
  // toute réponse 401 (session expirée, déconnexion) ramène à l'écran de connexion obligatoire
  const api = async (u, opt) => { const r = await fetch(u, opt); if (r.status === 401 && !u.startsWith('/api/auth/')) showLogin('Session expirée : reconnectez-vous.'); return r.json(); };
  const postJson = (u, body) => api(u, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });

  // ------------------------------------------------------------------ caméra
  const video = $('video'), overlay = $('overlay'), octx = overlay.getContext('2d');
  const grab = document.createElement('canvas'); grab.width = 480; grab.height = 360;
  const gctx = grab.getContext('2d');
  const capMode = () => document.querySelector('input[name=capmode]:checked').value;
  document.querySelectorAll('input[name=capmode]').forEach((r) => r.addEventListener('change', () => {
    $('capHint').textContent = capMode() === 'stream'
      ? 'Continu : signez face caméra, mains et épaules visibles. Le signe est reconnu quand vos mains redescendent ou s\'immobilisent.'
      : capMode() === 'spell' ? 'Épeler : cliquez sur « Enregistrer », épelez le mot (nom, médicament…) lettre par lettre, puis cliquez à nouveau (12 s max).'
      : 'Enregistrement : cliquez sur « Enregistrer un signe », signez, puis cliquez à nouveau.';
    if (state.capturing) { stopStreaming(); if (capMode() === 'stream') startStreaming(); }
    syncButtons();
  }));

  $('btnCam').addEventListener('click', async () => {
    if (state.stream) { stopCamera(); return; }
    try {
      const dev = $('camSel').value;
      state.stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480, ...(dev ? { deviceId: { exact: dev } } : {}) }, audio: false });
    } catch (e) { showAdvice([`Caméra inaccessible : ${e.name === 'NotAllowedError' ? 'autorisation refusée (icône caméra dans la barre d\'adresse)' : e.name === 'NotFoundError' ? 'aucune caméra détectée' : e.message}`]); refreshHealth(); return; }
    video.srcObject = state.stream; await video.play();
    overlay.width = video.videoWidth; overlay.height = video.videoHeight;
    state.capturing = true; $('btnCam').textContent = 'Arrêter la caméra';
    $('camState').textContent = 'Caméra active'; state.lastHands = performance.now(); setRecState('', 'En attente des mains');
    listDevices();
    if (capMode() === 'stream') startStreaming();
    syncButtons();
  });

  function stopCamera() {
    stopStreaming();
    state.stream?.getTracks().forEach((t) => t.stop()); state.stream = null; state.capturing = false;
    $('btnCam').textContent = 'Démarrer la caméra'; $('camState').textContent = 'Caméra arrêtée';
    octx.clearRect(0, 0, overlay.width, overlay.height); syncButtons();
    document.querySelectorAll('.detect span').forEach((el) => el.classList.remove('on'));
    showAdvice([]); setRecState('', 'Prêt');
  }
  function syncButtons() {
    $('btnRecord').disabled = !state.capturing || capMode() === 'stream';
    $('btnFlush').disabled = !state.capturing || capMode() !== 'stream';
  }

  function grabJpeg() {
    // Image NON inversée envoyée au serveur (gauche/droite du signeur conservées, comme GISLR).
    gctx.drawImage(video, 0, 0, grab.width, grab.height);
    if ((state.nGrab = (state.nGrab || 0) + 1) % 10 === 1) state.light = meanLight();
    return new Promise((res) => grab.toBlob(res, 'image/jpeg', 0.75));
  }

  // luminosité moyenne (0-255) sur une grille de points : détection d'un éclairage insuffisant
  function meanLight() {
    const d = gctx.getImageData(0, 0, grab.width, grab.height).data; let sum = 0, n = 0;
    for (let y = 8; y < grab.height; y += 16) for (let x = 8; x < grab.width; x += 16) {
      const k = (y * grab.width + x) * 4; sum += 0.299 * d[k] + 0.587 * d[k + 1] + 0.114 * d[k + 2]; n++;
    }
    return sum / n;
  }
  function showAdvice(list) { $('camAdvice').hidden = !list.length; $('camAdvice').innerHTML = list.map((t) => `<div>⚠ ${esc(t)}</div>`).join(''); }
  // Conseils de cadrage à partir de ce que MediaPipe voit réellement sur l'image
  function frameAdvice(msg) {
    const adv = [], seen = msg.seen || {}, now = performance.now();
    if (msg.hands?.length) state.lastHands = now;
    if (state.light != null && state.light < 60) adv.push('Éclairage insuffisant : ajoutez de la lumière face à vous.');
    if (!seen.face) adv.push('Visage non détecté : placez-vous face à la caméra.');
    else if (!seen.pose) adv.push('Épaules hors cadre : reculez un peu.');
    if (now - (state.lastHands || now) > 3000) adv.push('Mains non détectées : levez les mains dans le cadre pour signer.');
    showAdvice(adv);
  }
  function setRecState(kind, text) { $('recState').className = 'pill-state ' + kind; $('recState').textContent = text; }

  function startStreaming() {
    const proto = location.protocol === 'https:' ? 'wss' : 'ws';
    const ws = new WebSocket(`${proto}://${location.host}/ws/stream`); ws.binaryType = 'arraybuffer';
    state.ws = ws; state.waiting = false;
    ws.onopen = () => sendFrame();
    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.type === 'frame') {
        state.waiting = false; drawLandmarks(msg); frameAdvice(msg);
        $('camState').textContent = msg.active ? 'Signe en cours…' : (msg.hands?.length ? 'Mains détectées' : 'En attente des mains');
        if (msg.active) setRecState('busy', 'Signe en cours…');
        else if ($('recState').textContent === 'Signe en cours…') setRecState('busy', 'Analyse…');
        $('camState').classList.toggle('active', !!msg.active);
        setTimeout(sendFrame, 0);
      } else if (msg.type === 'sign') { showPrediction(msg); }
      else if (msg.type === 'error') { showAdvice([msg.reason]); setRecState('bad', 'Erreur'); }
    };
    ws.onclose = () => { if (state.ws === ws) { state.ws = null; if (state.capturing) { showAdvice(['Connexion au serveur de reconnaissance perdue : redémarrez la caméra.']); setRecState('bad', 'Service indisponible'); } } };
  }
  function stopStreaming() { if (state.ws) { const w = state.ws; state.ws = null; w.close(); } }

  async function sendFrame() {
    const ws = state.ws;
    if (!ws || ws.readyState !== 1 || state.waiting || !state.capturing) return;
    state.waiting = true;
    const blob = await grabJpeg();
    const head = new Float64Array([performance.now()]);
    const buf = new Uint8Array(8 + blob.size);
    buf.set(new Uint8Array(head.buffer), 0); buf.set(new Uint8Array(await blob.arrayBuffer()), 8);
    if (state.ws === ws && ws.readyState === 1) ws.send(buf); else state.waiting = false;
  }
  $('btnFlush').addEventListener('click', () => state.ws?.send(JSON.stringify({ cmd: 'flush' })));

  function drawLandmarks(msg) {
    octx.clearRect(0, 0, overlay.width, overlay.height);
    if (!msg.lm) return;
    const W = overlay.width, H = overlay.height;
    const HAND = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
    const line = (pts, pairs, col) => {
      octx.strokeStyle = col; octx.lineWidth = 3;
      for (const [a, b] of pairs) { const p = pts[a], q = pts[b]; if (p[0] < 0 || q[0] < 0) continue;
        octx.beginPath(); octx.moveTo(p[0] * W, p[1] * H); octx.lineTo(q[0] * W, q[1] * H); octx.stroke(); }
    };
    if (msg.seen) for (const [k, el] of Object.entries({ face: 'dFace', left_hand: 'dLeft', right_hand: 'dRight', pose: 'dPose' }))
      $(el).classList.toggle('on', !!msg.seen[k]);
    line(msg.lm.pose, [[11,12],[11,13],[13,15],[12,14],[14,16]], 'rgba(255,255,255,.7)');
    line(msg.lm.left_hand, HAND, '#B6D8F2'); line(msg.lm.right_hand, HAND, '#e8a0aa');
  }

  // Mode enregistrement manuel
  $('btnRecord').addEventListener('click', async () => {
    if (!state.recording) {
      state.recording = true; state.recFrames = []; state.recT = [];
      $('btnRecord').textContent = '■ Terminer'; $('btnRecord').classList.add('recording'); $('recDot').hidden = false;
      const t0 = performance.now();
      const loop = async () => {
        if (!state.recording) return;
        const blob = await grabJpeg();
        const b64 = await new Promise((r) => { const fr = new FileReader(); fr.onload = () => r(fr.result); fr.readAsDataURL(blob); });
        state.recFrames.push(b64); state.recT.push(performance.now() - t0);
        if (state.recT.at(-1) > (capMode() === 'spell' ? 12000 : 6000)) { $('btnRecord').click(); return; }
        setTimeout(loop, 1000 / 20);
      };
      loop();
    } else {
      state.recording = false; $('btnRecord').textContent = '● Enregistrer un signe';
      $('btnRecord').classList.remove('recording'); $('recDot').hidden = true;
      $('signBig').textContent = 'Analyse…'; setRecState('busy', 'Analyse…');
      showAdvice(state.light != null && state.light < 60 ? ['Éclairage insuffisant : ajoutez de la lumière face à vous.'] : []);
      if (capMode() === 'spell') { showSpelling(await postJson('/api/fingerspell', { frames: state.recFrames, t: state.recT })); return; }
      const r = await fetch('/api/recognize', { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ frames: state.recFrames, t: state.recT }) });
      showPrediction(await r.json());
    }
  });

  // ------------------------------------------------------------------ prédictions -> phrase
  function showPrediction(p) {
    const big = $('signBig');
    $('uncertainNote').hidden = true;
    if (!p.ok) { big.textContent = p.reason || 'Non reconnu'; big.className = 'big uncertain'; $('topBars').innerHTML = ''; $('confLine').textContent = ''; setRecState('bad', 'Non reconnu'); return; }
    big.textContent = p.label + (p.uncertain ? ' ?' : '');
    $('confLine').textContent = `Confiance : ${(100 * p.top[0].p).toFixed(0)} %` + (p.uncertain ? ` (sous le seuil de ${(100 * (state.status?.confidence_min ?? 0.35)).toFixed(0)} %)` : '');
    setRecState(p.uncertain ? 'warn' : 'ok', p.uncertain ? 'Incertain' : 'Reconnu');
    $('uncertainNote').hidden = !p.uncertain;
    big.className = 'big' + (p.uncertain ? ' uncertain' : '');
    $('topBars').innerHTML = p.top.map((t, i) => `<div class="bar"><button class="linkish" data-g="${esc(t.gloss)}" title="Choisir ce signe">${esc(t.gloss)}</button>
      <div class="track"><div class="fill" style="width:${(100 * t.p).toFixed(1)}%"></div></div><span>${(100 * t.p).toFixed(0)} %</span></div>`).join('');
    $('topBars').querySelectorAll('button').forEach((b) => b.addEventListener('click', () => {
      // correction manuelle : remplace le dernier signe ajouté par l'alternative choisie
      const pos = { type: 'sign', top: [{ gloss: b.dataset.g, p: 1 }], manual: true };
      if (state.glosses.length) { state.glosses[state.glosses.length - 1] = b.dataset.g; state.positions[state.positions.length - 1] = pos; }
      else { state.glosses.push(b.dataset.g); state.positions.push(pos); }
      renderChips(); $('uncertainNote').hidden = true; setRecState('ok', 'Corrigé');
    }));
    if (!p.uncertain) { state.glosses.push(p.gloss); state.positions.push({ type: 'sign', top: p.top }); renderChips(); }
    else big.title = 'Confiance faible : cliquez sur une proposition pour l\'ajouter, ou répétez le signe.';
  }
  function showSpelling(p) {
    const big = $('signBig');
    $('uncertainNote').hidden = true;
    if (!p.ok) { big.textContent = p.reason || 'Non reconnu'; big.className = 'big uncertain'; $('topBars').innerHTML = ''; setRecState('bad', 'Non reconnu'); return; }
    big.textContent = 'Épelé : ' + p.top[0].text.toUpperCase(); big.className = 'big';
    setRecState('ok', 'Épelé'); $('confLine').textContent = `Probabilité relative : ${(100 * p.top[0].p).toFixed(0)} %`;
    $('topBars').innerHTML = p.top.map((t) => `<div class="bar"><button class="linkish" data-t="${esc(t.text)}" title="Retenir cette lecture">${esc(t.text.toUpperCase())}</button>
      <div class="track"><div class="fill" style="width:${(100 * t.p).toFixed(1)}%"></div></div><span>${(100 * t.p).toFixed(0)} %</span></div>`).join('')
      + '<div class="hint">Probabilités relatives entre les lectures du décodeur (sans dictionnaire).</div>';
    $('topBars').querySelectorAll('button').forEach((b) => b.addEventListener('click', () => {
      state.glosses[state.glosses.length - 1] = 'fs:' + b.dataset.t;
      state.positions[state.positions.length - 1] = { type: 'fingerspell', top: [{ text: b.dataset.t, p: 1 }], manual: true };
      renderChips();
    }));
    state.glosses.push('fs:' + p.top[0].text); state.positions.push({ type: 'fingerspell', top: p.top }); renderChips();
  }
  function renderChips() { $('glossChips').innerHTML = state.glosses.map((g) => g.startsWith('fs:') ? `<span class="g fs">${esc(g.slice(3).toUpperCase().split('').join('-'))}</span>` : `<span class="g">${esc(g.toUpperCase())}</span>`).join(''); }
  $('btnUndo').addEventListener('click', () => { state.glosses.pop(); state.positions.pop(); renderChips(); });
  $('btnClear').addEventListener('click', () => { state.glosses = []; state.positions = []; renderChips(); $('englishOut').innerHTML = ''; $('aiReadings').innerHTML = ''; state.lastEnglish = ''; $('btnRepeat').disabled = true; });
  $('btnRepeat').addEventListener('click', () => speak(state.lastEnglish));

  $('btnSpeak').addEventListener('click', async () => {
    if (!state.glosses.length) return;
    $('aiReadings').innerHTML = '';
    if (aiOn()) {
      $('englishOut').innerHTML = '<span class="gl">Claude analyse les candidats du modèle…</span>';
      const ctx = state.history.slice(-4).map((h) => `${h.speaker}: ${h.text}`).join(' | ');
      const res = await postJson('/api/ai/asl2en', { positions: state.positions, context: ctx });
      if (res.ok) { showReadings(res); state.glosses = []; state.positions = []; renderChips(); return; }
      $('aiReadings').innerHTML = `<div class="warn"><div>IA indisponible (${esc(res.reason)}) : traduction par règles.</div></div>`;
    }
    const res = await postJson('/api/gloss2en', { glosses: state.glosses.map((g) => (g.startsWith('fs:') ? g.slice(3) : g)) });
    $('englishOut').innerHTML = `${esc(res.english)}<span class="gl">Glosses ASL : ${esc(res.gloss)} · traduction par règles</span>`;
    speak(res.english);
    addHistory('patient', 'ASL → EN', res.gloss, res.english, state.glosses.slice());
    state.glosses = []; state.positions = []; renderChips();
  });
  function showReadings(res) {
    const glossOf = (r) => r.choices.map((c) => (c ? c.toUpperCase() : '∅')).join(' ');
    const pick = (r) => {
      $('englishOut').innerHTML = `${esc(r.english)}<span class="gl">Glosses retenues : ${esc(glossOf(r))} · probabilité relative ${pct(r.p_rel)} (${esc(res.model)})</span>`;
      speak(r.english);
      addHistory('patient', 'ASL → EN (IA)', glossOf(r), r.english, r.choices.filter(Boolean));
    };
    $('aiReadings').innerHTML = res.readings.map((r, i) => `<button class="reading${i ? '' : ' best'}" data-i="${i}" title="Cliquer pour lire cette interprétation">
      <span class="en">${esc(r.english)}</span><span class="pr">${pct(r.p_rel)}</span>
      <span class="det">${esc(glossOf(r))} · reconnaissance (modèle) ${(100 * r.p_reco).toFixed(1)} % · plausibilité (Claude) ${pct(r.plausibility)}${r.skipped ? ` · ${r.skipped} signe(s) écarté(s)` : ''}</span></button>`).join('')
      + (res.note ? `<div class="hint">Note de l'IA : ${esc(res.note)}</div>` : '')
      + '<div class="hint">Probabilité relative = reconnaissance mesurée par le modèle × plausibilité estimée par Claude, normalisée entre les propositions.</div>';
    $('aiReadings').querySelectorAll('.reading').forEach((b) => b.addEventListener('click', () => pick(res.readings[+b.dataset.i])));
    pick(res.readings[0]);
  }

  // ------------------------------------------------------------------ synthèse vocale
  function loadVoices() {
    const vs = speechSynthesis.getVoices().filter((v) => v.lang.startsWith('en'));
    $('voiceSel').innerHTML = vs.map((v, i) => `<option value="${i}">${esc(v.name)} (${v.lang})</option>`).join('');
    state.voices = vs;
    const v = localStorage.getItem('asl_voice'); if (v != null && +v < vs.length) $('voiceSel').value = v;
  }
  if ('speechSynthesis' in window) { loadVoices(); speechSynthesis.onvoiceschanged = loadVoices; }
  function speak(text) {
    if (!('speechSynthesis' in window) || !text) return;
    state.lastEnglish = text; $('btnRepeat').disabled = false;
    speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text); u.lang = 'en-US'; u.rate = +$('rate').value; u.volume = +$('volume').value;
    const v = state.voices?.[+$('voiceSel').value]; if (v) u.voice = v;
    speechSynthesis.speak(u);
  }

  // ------------------------------------------------------------------ micro (dictée)
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  let recog = null;
  if (!SR) { $('btnMic').disabled = true; $('micState').textContent = 'Dictée non prise en charge par ce navigateur (utiliser Chrome ou Edge).'; }
  $('btnMic').addEventListener('click', () => {
    if (recog) { recog.stop(); return; }
    recog = new SR(); recog.lang = 'en-US'; recog.interimResults = true; recog.continuous = false;
    recog.onresult = (e) => { $('enText').value = Array.from(e.results).map((r) => r[0].transcript).join(' '); };
    recog.onend = () => { recog = null; $('btnMic').textContent = '🎤 Dicter'; $('micState').textContent = ''; if ($('enText').value.trim()) translateEn(); };
    recog.onerror = (e) => { $('micState').textContent = 'Erreur micro : ' + e.error; };
    recog.start(); $('btnMic').textContent = '■ Arrêter'; $('micState').textContent = 'Écoute…';
  });

  // ------------------------------------------------------------------ anglais -> ASL + avatar
  const avatar = new SignAvatar($('avatar'));
  window.aslAvatar = avatar; // utilisé par avatar_vrm.js si un modèle VRM est fourni
  avatar.onchange = (a) => {
    const c = a.current();
    $('btnPlay').textContent = a.playing ? '❚❚ Pause' : '▶ Lire';
    $('avatarCaption').textContent = c ? `Signe ${a.idx + 1}/${a.clips.length} : ${c.gloss.toUpperCase()} (${c.label})` : 'Avatar : en attente d\'une phrase';
    document.querySelectorAll('#glossLine .g[data-i]').forEach((el) => el.classList.toggle('current', +el.dataset.i === a.idx));
  };
  $('btnPlay').addEventListener('click', () => avatar.toggle());
  $('btnStop').addEventListener('click', () => { avatar.pause(); avatar.goto(0); });
  $('btnReplay').addEventListener('click', () => { avatar.goto(0); avatar.play(); });
  function setAnimState(kind, text) { $('animState').className = 'pill-state ' + kind; $('animState').textContent = text; }
  $('btnNext').addEventListener('click', () => avatar.next());
  $('btnPrev').addEventListener('click', () => avatar.prev());
  $('speed').addEventListener('input', (e) => { avatar.speed = +e.target.value; $('speedVal').textContent = (+e.target.value).toFixed(2) + '×'; });
  $('loop').addEventListener('change', (e) => { avatar.loop = e.target.checked; });
  $('yaw').addEventListener('input', (e) => { avatar.yaw = (+e.target.value * Math.PI) / 180; if (!avatar.renderer) avatar._render(); });
  $('btnTranslate').addEventListener('click', translateEn);
  $('enText').addEventListener('keydown', (e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); translateEn(); } });

  async function translateEn() {
    const text = $('enText').value.trim(); if (!text) return;
    $('aiEn').innerHTML = ''; $('origText').textContent = text; setAnimState('busy', 'Génération de l\'animation…');
    if (aiOn()) {
      $('aiEn').innerHTML = '<span class="hint">Claude adapte la phrase au vocabulaire signable…</span>';
      const res = await postJson('/api/ai/en2asl', { text });
      if (res.ok) { await playAi(text, res); return; }
      $('aiEn').innerHTML = `<div class="warn"><div>IA indisponible (${esc(res.reason)}) : traduction par règles.</div></div>`;
    }
    const res = await postJson('/api/en2asl', { text });
    const oov = res.tokens.filter((t) => t.status === 'hors_vocabulaire').map((t) => t.word);
    const warns = [...res.warnings];
    if (oov.length) warns.push(`Sans signe dans les données : ${oov.join(', ')}. À épeler (tirets), à montrer ou à écrire ; l'IA Claude peut proposer un équivalent signable.`);
    $('enWarn').innerHTML = warns.map((w) => `<div>${esc(w)}</div>`).join('');
    $('tokTable').innerHTML = '<tr><th>Mot</th><th>Signe</th><th>Statut</th></tr>' +
      res.tokens.map((t) => `<tr><td>${esc(t.word)}</td><td>${esc(t.gloss || '—')}</td><td>${esc(t.status)}</td></tr>`).join('');
    const clips = []; const prov = [];
    for (const a of res.animations) {
      if (!a.available) continue;
      const m = await (await fetch('/api/sign/' + encodeURIComponent(a.gloss))).json();
      if (m.frames) { clips.push(SignAvatar.prepare(m)); prov.push(m); }
    }
    let ci = 0;
    $('glossLine').innerHTML = res.animations.map((a) => a.available
      ? `<span class="g" data-i="${ci++}" title="Cliquer pour revoir">${esc(a.gloss.toUpperCase())}</span>`
      : `<span class="g missing" title="Pas d'animation de référence">${esc(a.gloss.toUpperCase())}</span>`).join('')
      + oov.map((w) => `<span class="g fs" title="Mot hors vocabulaire : à épeler">${esc(w.toUpperCase().split('').join('-'))}</span>`).join('') || '<span class="hint">Aucun signe</span>';
    $('glossLine').querySelectorAll('.g[data-i]').forEach((el) => el.addEventListener('click', () => { avatar.goto(+el.dataset.i); avatar.play(); }));
    $('provList').innerHTML = prov.map((m) => `<div><b>${esc(m.gloss.toUpperCase())}</b> : ${esc(m.meta.source || m.meta.origin)} · ${esc(m.meta.file || m.meta.asset_id || '')} · ${m.frames.length} frames · mains visibles ${m.meta.hand_presence != null ? Math.round(100 * m.meta.hand_presence) + ' %' : '—'}</div>`).join('');
    avatar.setClips(clips); if (clips.length) avatar.play();
    reportAnim(clips.length, res.animations.length - clips.length + oov.length);
    addHistory('doctor', 'EN → ASL', res.glosses.map((g) => g.toUpperCase()).join(' '), text, res.glosses);
  }

  async function playAi(text, res) {
    const clips = [], prov = [];
    let ci = 0;
    const chips = [];
    for (const it of res.items) {
      const tip = `${it.source} · ${it.match} · confiance ${pct(it.confidence)}`;
      if (it.kind === 'sign' && it.available) {
        const m = await (await fetch('/api/sign/' + encodeURIComponent(it.gloss))).json();
        if (m.frames) { clips.push(SignAvatar.prepare(m)); prov.push(m); chips.push(`<span class="g" data-i="${ci++}" title="${esc(tip)}">${esc(it.gloss.toUpperCase())}</span>`); continue; }
      }
      if (it.kind === 'sign') chips.push(`<span class="g missing" title="${esc(tip)} · pas d'animation de référence">${esc(it.gloss.toUpperCase())}</span>`);
      else if (it.kind === 'fingerspell') chips.push(`<span class="g fs" title="${esc(tip)} · à épeler">${esc(it.letters.split('').join('-'))}</span>`);
      else if (it.kind === 'point') chips.push(`<span class="g pt" title="${esc(tip)} · pointer du doigt">${esc(it.gloss)}</span>`);
      else if (it.kind === 'write') chips.push(`<span class="g wr" title="${esc(tip)} · à écrire">✎ ${esc(it.letters)}</span>`);
    }
    $('glossLine').innerHTML = chips.join('') || '<span class="hint">Aucun signe</span>';
    $('glossLine').querySelectorAll('.g[data-i]').forEach((el) => el.addEventListener('click', () => { avatar.goto(+el.dataset.i); avatar.play(); }));
    const warns = [];
    if (res.items.some((i) => i.kind === 'fingerspell')) warns.push('Mots à épeler (tirets) : l\'avatar ne les signe pas encore, les épeler ou les écrire.');
    if (res.items.some((i) => i.kind === 'point')) warns.push('IX-me / IX-you = pointer vers soi / vers le patient.');
    if (res.items.some((i) => i.kind === 'write')) warns.push('Nombres, doses ou dates : à montrer par écrit.');
    if (res.rejected?.length) warns.push('Signes proposés par l\'IA mais absents du vocabulaire, remplacés par une épellation : ' + res.rejected.join(', '));
    $('enWarn').innerHTML = warns.map((w) => `<div>${esc(w)}</div>`).join('');
    $('aiEn').innerHTML = `<div class="bt">Ce que le patient comprendra : <b>${esc(res.back_translation)}</b></div>
      <div class="hint">Sens conservé (estimation Claude) : <span class="conf">${pct(res.meaning_preserved)}</span> · ${esc(res.model)}${res.note ? ' · ' + esc(res.note) : ''}</div>`;
    $('tokTable').innerHTML = '<tr><th>Source</th><th>Rendu ASL</th><th>Correspondance</th><th>Confiance</th></tr>' +
      res.items.map((t) => `<tr><td>${esc(t.source)}</td><td>${esc(t.gloss || t.letters || '—')} <span class="hint">(${esc(t.kind)})</span></td><td>${esc(t.match)}</td><td class="conf">${pct(t.confidence)}</td></tr>`).join('');
    $('provList').innerHTML = prov.map((m) => `<div><b>${esc(m.gloss.toUpperCase())}</b> : ${esc(m.meta.source || m.meta.origin)} · ${esc(m.meta.file || m.meta.asset_id || '')} · ${m.frames.length} frames</div>`).join('');
    avatar.setClips(clips); if (clips.length) avatar.play();
    reportAnim(clips.length, res.items.filter((i) => i.kind !== 'omit').length - clips.length);
    const glossTxt = res.items.filter((i) => i.kind !== 'omit').map((i) => i.gloss ? i.gloss.toUpperCase() : (i.kind === 'fingerspell' ? 'fs-' + i.letters : '✎' + i.letters)).join(' ');
    addHistory('doctor', 'EN → ASL (IA)', glossTxt, text, res.items.filter((i) => i.kind === 'sign').map((i) => i.gloss));
  }
  function reportAnim(nOk, nMissing) {
    if (!nOk) setAnimState('bad', 'Aucune animation disponible');
    else setAnimState(nMissing ? 'warn' : 'ok', `${nOk} signe${nOk > 1 ? 's' : ''} animé${nOk > 1 ? 's' : ''}` + (nMissing ? ` · ${nMissing} sans animation` : ' · prêt'));
  }
  // rejoue une suite de glosses (historique) sur l'avatar
  async function playGlosses(glosses, label) {
    go('avatar');
    const anim = new Set(state.status?.avatar_signs || []);
    const lower = new Map([...anim].map((g) => [g.toLowerCase(), g]));
    const clips = [], chips = [];
    for (const g0 of glosses) {
      const g = anim.has(g0) ? g0 : lower.get(String(g0).toLowerCase());
      if (g) { const m = await (await fetch('/api/sign/' + encodeURIComponent(g))).json(); if (m.frames) { chips.push(`<span class="g" data-i="${clips.length}">${esc(g.toUpperCase())}</span>`); clips.push(SignAvatar.prepare(m)); continue; } }
      chips.push(`<span class="g missing">${esc(String(g0).toUpperCase())}</span>`);
    }
    $('origText').textContent = label; $('glossLine').innerHTML = chips.join('') || '<span class="hint">Aucun signe</span>';
    $('glossLine').querySelectorAll('.g[data-i]').forEach((el) => el.addEventListener('click', () => { avatar.goto(+el.dataset.i); avatar.play(); }));
    $('enWarn').innerHTML = ''; $('aiEn').innerHTML = '';
    avatar.setClips(clips); if (clips.length) avatar.play(); reportAnim(clips.length, glosses.length - clips.length);
  }

  // ------------------------------------------------------------------ historique
  const nowStamp = () => { const d = new Date(), z = (n) => String(n).padStart(2, '0'); return `${d.getFullYear()}-${z(d.getMonth() + 1)}-${z(d.getDate())} ${z(d.getHours())}:${z(d.getMinutes())}:${z(d.getSeconds())}`; };
  async function addHistory(speaker, direction, gloss, text, glosses = []) {
    const item = { t: nowStamp(), speaker, direction, gloss, text, glosses };
    state.history.push(item); if ((state.viewSession || state.session) === state.session) renderHistory();
    renderDashSession();
    try {
      const r = await postJson('/api/history', { session: state.session, ...item });
      if (r.item) Object.assign(item, { id: r.item.id, t: r.item.t });
      if ((state.viewSession || state.session) === state.session) renderHistory();
    } catch (e) { /* serveur hors ligne : l'entrée reste affichée localement */ }
  }
  function renderHistory() {
    const items = state.viewItems ?? state.history;
    $('histEmpty').hidden = items.length > 0;
    $('history').innerHTML = items.map((h, k) => {
      const asl2en = h.speaker === 'patient';
      const orig = asl2en ? `<span class="glosses">${esc(h.gloss)}</span>` : esc(h.text);
      const res = asl2en ? esc(h.text) : `<span class="glosses">${esc(h.gloss)}</span>`;
      return `<tr><td class="ts">${esc(h.t)}</td><td><span class="dir ${asl2en ? 'p' : 'd'}">${asl2en ? 'ASL → texte' : 'Texte → ASL'}</span>${/IA/.test(h.direction || '') ? '<span class="hint"> · IA</span>' : ''}</td>
        <td>${orig}</td><td>${res}</td>
        <td class="acts"><button class="mini" data-k="${k}" data-act="replay" title="${asl2en ? 'Relire à voix haute' : 'Rejouer sur l\'avatar'}">${asl2en ? '🔊' : '▶'}</button>${h.id ? `<button class="mini danger" data-k="${k}" data-act="del" title="Supprimer cette traduction">✕</button>` : ''}</td></tr>`;
    }).join('');
    $('history').querySelectorAll('button').forEach((b) => b.addEventListener('click', async () => {
      const h = items[+b.dataset.k];
      if (b.dataset.act === 'replay') {
        if (h.speaker === 'patient') speak(h.text);
        else playGlosses(h.glosses?.length ? h.glosses : String(h.gloss || '').split(' ').filter(Boolean), h.text);
      } else if (confirm('Supprimer définitivement cette traduction ?')) {
        await api(`/api/history?session=${encodeURIComponent(state.viewSession || state.session)}&id=${encodeURIComponent(h.id)}`, { method: 'DELETE' });
        await openHistory();
      }
    }));
  }
  async function loadSession(sid) {
    const r = await api('/api/history?session=' + encodeURIComponent(sid));
    if (!r.sessions) return r;
    state.viewSession = sid;
    const opt = (x) => `<option value="${esc(x.id)}"${x.id === sid ? ' selected' : ''}>${x.id === state.session ? '● En cours · ' : ''}${esc(x.updated)}${x.reason ? ' · ' + esc(x.reason) : ''} · ${x.n} traduction${x.n > 1 ? 's' : ''}</option>`;
    const groups = new Map();
    for (const x of r.sessions) { const k = x.legacy ? 'Sessions antérieures (sans dossier patient)' : 'Patient : ' + x.patient_name; if (!groups.has(k)) groups.set(k, []); groups.get(k).push(x); }
    $('sessionSel').innerHTML = [...groups].map(([k, xs]) => `<optgroup label="${esc(k)}">${xs.map(opt).join('')}</optgroup>`).join('');
    if (sid === state.session) { state.history = r.items; state.viewItems = null; } else state.viewItems = r.items;
    renderHistory();
    return r;
  }
  async function loadHistory() {
    try { await loadSession(state.session); renderDashSession(); } catch (e) { /* serveur hors ligne */ }
  }
  async function openHistory() {
    const locked = !!localStorage.getItem('aslPin') && !state.unlocked;
    $('histLock').hidden = !locked; $('histBody').hidden = locked;
    const days = +localStorage.getItem('aslRetention') || 0;
    $('retentionNote').textContent = days ? `Conservation : les sessions de plus de ${days} jour${days > 1 ? 's' : ''} sont supprimées automatiquement.` : 'Conservation : jusqu\'à suppression manuelle (réglable dans Paramètres → Confidentialité).';
    if (!locked) try { await loadSession(state.viewSession || state.session); } catch (e) { /* hors ligne */ }
  }
  $('sessionSel').addEventListener('change', (e) => loadSession(e.target.value));
  ['btnNewSession', 'btnNewSession3', 'btnChangePatient'].forEach((id) => $(id).addEventListener('click', () => {
    if (confirm('Terminer cette consultation et passer à un autre patient ?')) endConsultation();
  }));
  $('btnDelSession').addEventListener('click', async () => {
    const sid = state.viewSession || state.session;
    if (!confirm('Supprimer définitivement toutes les traductions de cette session ?')) return;
    await api('/api/history?session=' + encodeURIComponent(sid), { method: 'DELETE' });
    if (sid === state.session) { state.session = null; localStorage.removeItem('aslConsult'); askPatient(); } else { state.viewSession = state.session; await openHistory(); }
  });
  $('btnExport').addEventListener('click', () => {
    const items = state.viewItems ?? state.history, sid = state.viewSession || state.session;
    const blob = new Blob([JSON.stringify({ session: sid, items }, null, 2)], { type: 'application/json' });
    const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = `consultation_${sid}.json`; a.click();
  });
  // verrou par code : empreinte SHA-256 stockée dans ce navigateur (verrou d'écran local, pas un chiffrement)
  const sha = async (t) => [...new Uint8Array(await crypto.subtle.digest('SHA-256', new TextEncoder().encode('asl-med:' + t)))].map((b) => b.toString(16).padStart(2, '0')).join('');
  $('btnUnlock').addEventListener('click', async () => {
    if (await sha($('pinIn').value) === localStorage.getItem('aslPin')) { state.unlocked = true; $('pinIn').value = ''; $('pinMsg').textContent = ''; openHistory(); }
    else $('pinMsg').textContent = 'Code incorrect';
  });
  $('pinIn').addEventListener('keydown', (e) => { if (e.key === 'Enter') $('btnUnlock').click(); });

  // ------------------------------------------------------------------ tableau de bord
  const age = (dob) => { const d = new Date(dob), n = new Date(); let a = n.getFullYear() - d.getFullYear(); if (n < new Date(n.getFullYear(), d.getMonth(), d.getDate())) a--; return a; };
  function patientCard(pt, c) {
    if (!pt) return '<p class="hint">Aucun patient.</p>';
    return `<p class="pt-name">${esc(pt.last_name.toUpperCase())} ${esc(pt.first_name)}</p>
      <p class="hint">${age(pt.birth_date)} ans · né(e) le ${esc(pt.birth_date)}${pt.sex ? ' · ' + esc(pt.sex) : ''}${pt.file_number ? ' · dossier ' + esc(pt.file_number) : ''}</p>
      ${pt.allergies ? `<p class="allergy">⚠ Allergies : ${esc(pt.allergies)}</p>` : ''}
      ${pt.history ? `<p class="hint">Antécédents : ${esc(pt.history)}</p>` : ''}
      ${c ? `<p><b>Motif :</b> ${esc(c.reason)}</p><p class="hint">Début : ${esc(c.started)}</p>` : ''}`;
  }
  function renderDashSession() {
    const n = state.history.length, last = state.history.at(-1);
    $('dashSession').innerHTML = `<div class="cc-grid"><div>${patientCard(state.patient, state.consultation)}</div>` +
      `<div class="cc-stats"><p class="cc-count"><b>${n}</b> <span>traduction${n > 1 ? 's' : ''} dans cette consultation.</span></p>` +
      (last ? `<p class="hint">Dernière : ${esc(last.t)} · ${last.speaker === 'patient' ? 'ASL → texte' : 'Texte → ASL'} · « ${esc(last.text)} »</p>` : '') + '</div></div>';
  }
  async function permState(name) { try { return (await navigator.permissions.query({ name })).state; } catch (e) { return 'unknown'; } }
  const PERM = { granted: 'autorisée', prompt: 'à autoriser', denied: 'refusée', unknown: 'inconnue' };
  async function refreshHealth() {
    const st = state.status, rows = [];
    let devs = [];
    try { devs = await navigator.mediaDevices.enumerateDevices(); } catch (e) { /* pas d'accès */ }
    const nCam = devs.filter((d) => d.kind === 'videoinput').length, nMic = devs.filter((d) => d.kind === 'audioinput').length;
    const [pc, pm] = await Promise.all([permState('camera'), permState('microphone')]);
    const lvl = (perm, n) => (!n || perm === 'denied' ? false : perm === 'granted' ? true : null);
    const dots = [];
    const dot = (ok, name) => dots.push(`<span class="hd ${ok === true ? 'ok' : ok === false ? 'bad' : 'warn'}"><span class="dot"></span>${name}</span>`);
    const row = (ok, name, detail) => rows.push(`<li class="${ok === true ? 'ok' : ok === false ? 'bad' : 'warn'}"><span class="dot"></span><b>${name}</b><span>${esc(detail)}</span></li>`);
    if (!navigator.mediaDevices) row(false, 'Caméra', 'accès impossible (ouvrir l\'application via http://localhost)');
    else row(lvl(pc, nCam), 'Caméra', nCam ? `${nCam} détectée${nCam > 1 ? 's' : ''} · autorisation ${PERM[pc]}` : 'aucune caméra détectée');
    row(lvl(pm, nMic), 'Microphone', nMic ? `${nMic} détecté${nMic > 1 ? 's' : ''} · autorisation ${PERM[pm]}` : 'aucun micro détecté');
    row(!!SR, 'Dictée vocale', SR ? 'disponible (en-US)' : 'non prise en charge par ce navigateur (Chrome ou Edge)');
    const nv = state.voices?.length ?? 0;
    row('speechSynthesis' in window && nv > 0, 'Synthèse vocale', 'speechSynthesis' in window ? `${nv} voix anglaise${nv > 1 ? 's' : ''}` : 'non prise en charge');
    if (!st) row(false, 'Serveur IA', 'en chargement ou injoignable');
    else {
      row(!!st.model, 'Reconnaissance des signes', st.model ? `${st.model.arch.toUpperCase()} · ${st.model.n_classes} signes` : (st.model_error || 'modèle absent'));
      row(!!st.fingerspell, 'Épellation', st.fingerspell ? 'modèle CTC chargé' : (st.fingerspell_error || 'modèle absent'));
      row(st.avatar_signs.length > 0, 'Avatar 3D', `${st.avatar_signs.length} signes animés` + (st.avatar_human ? ' · avatar humain' : ''));
      row(st.llm?.available ? (aiOn() ? true : null) : null, 'IA Claude', st.llm?.available ? (aiOn() ? `active · ${st.llm.model}` : 'disponible, désactivée') : 'inactive (pas de clé API) · traduction par règles');
    }
    const camOk = navigator.mediaDevices ? lvl(pc, nCam) : false;
    dot(camOk, 'Caméra'); dot(lvl(pm, nMic), 'Micro');
    dot('speechSynthesis' in window && nv > 0, 'Voix'); dot(st ? !!st.model : false, 'Modèle');
    $('healthDots').innerHTML = dots.join('');
    $('health').innerHTML = rows.join('');
  }
  $('btnCheck').addEventListener('click', async () => {
    // demande explicite des autorisations, puis libération immédiate des périphériques
    for (const c of [{ video: true }, { audio: true }]) {
      try { (await navigator.mediaDevices.getUserMedia(c)).getTracks().forEach((t) => t.stop()); } catch (e) { /* refus : affiché par l'état */ }
    }
    await listDevices(); refreshHealth();
  });

  // ------------------------------------------------------------------ paramètres
  const pref = (k, d) => localStorage.getItem('asl_' + k) ?? d;
  const setPref = (k, v) => localStorage.setItem('asl_' + k, v);
  async function listDevices() {
    let devs = [];
    try { devs = await navigator.mediaDevices.enumerateDevices(); } catch (e) { return; }
    const cams = devs.filter((d) => d.kind === 'videoinput'), mics = devs.filter((d) => d.kind === 'audioinput');
    const cur = pref('cam', '');
    $('camSel').innerHTML = '<option value="">Caméra par défaut</option>' + cams.filter((d) => d.deviceId).map((d, i) => `<option value="${esc(d.deviceId)}"${d.deviceId === cur ? ' selected' : ''}>${esc(d.label || 'Caméra ' + (i + 1))}</option>`).join('');
    $('camSelHint').textContent = cams.length ? `${cams.length} caméra${cams.length > 1 ? 's' : ''} détectée${cams.length > 1 ? 's' : ''}.` + (cams.some((d) => !d.label) ? ' Les noms apparaissent après autorisation (Tableau de bord → Vérifier).' : '') : 'Aucune caméra détectée.';
    $('micList').textContent = mics.length ? 'Micros détectés : ' + mics.map((d, i) => d.label || 'Micro ' + (i + 1)).join(' · ') : 'Aucun micro détecté.';
  }
  $('camSel').addEventListener('change', () => { setPref('cam', $('camSel').value); if (state.stream) { stopCamera(); $('btnCam').click(); } });
  $('btnMicTest').addEventListener('click', async () => {
    if (state.micTest) { state.micTest(); return; }
    let stream;
    try { stream = await navigator.mediaDevices.getUserMedia({ audio: true }); } catch (e) { $('micList').textContent = 'Micro inaccessible : ' + e.message; return; }
    const ctx = new AudioContext(), an = ctx.createAnalyser(); an.fftSize = 512; ctx.createMediaStreamSource(stream).connect(an);
    const buf = new Uint8Array(an.fftSize); let raf;
    const loop = () => { an.getByteTimeDomainData(buf); let m = 0; for (const v of buf) m = Math.max(m, Math.abs(v - 128)); $('micLevel').style.width = Math.min(100, (m / 128) * 180) + '%'; raf = requestAnimationFrame(loop); };
    loop(); $('btnMicTest').textContent = 'Arrêter le test'; listDevices();
    state.micTest = () => { cancelAnimationFrame(raf); stream.getTracks().forEach((t) => t.stop()); ctx.close(); state.micTest = null; $('micLevel').style.width = '0'; $('btnMicTest').textContent = 'Tester le micro'; };
    setTimeout(() => state.micTest && state.micTest(), 15000);
  });
  [['rate', '1'], ['volume', '1']].forEach(([id, d]) => { $(id).value = pref(id, d); $(id).addEventListener('input', () => setPref(id, $(id).value)); });
  $('voiceSel').addEventListener('change', () => setPref('voice', $('voiceSel').value));
  $('btnVoiceTest').addEventListener('click', () => speak('Hello. Where does it hurt?'));
  const applySpeed = (v) => { $('speed').value = v; avatar.speed = +v; $('speedVal').textContent = (+v).toFixed(2) + '×'; $('speedDefault').value = v; $('speedDefaultVal').textContent = (+v).toFixed(2) + '×'; };
  applySpeed(pref('speed', '0.75'));
  $('speedDefault').addEventListener('input', (e) => { setPref('speed', e.target.value); applySpeed(e.target.value); });
  $('loopDefault').checked = $('loop').checked = avatar.loop = pref('loop', '0') === '1';
  $('loopDefault').addEventListener('change', (e) => { setPref('loop', e.target.checked ? '1' : '0'); $('loop').checked = avatar.loop = e.target.checked; });
  const applyDisplay = () => { document.documentElement.style.fontSize = (16 * +pref('textSize', '1')) + 'px'; document.body.classList.toggle('contrast', pref('contrast', '0') === '1'); };
  $('textSize').value = pref('textSize', '1'); $('contrast').checked = pref('contrast', '0') === '1'; applyDisplay();
  $('textSize').addEventListener('change', (e) => { setPref('textSize', e.target.value); applyDisplay(); });
  $('contrast').addEventListener('change', (e) => { setPref('contrast', e.target.checked ? '1' : '0'); applyDisplay(); });
  $('retention').value = localStorage.getItem('aslRetention') || '0';
  $('retention').addEventListener('change', async (e) => { localStorage.setItem('aslRetention', e.target.value); await applyRetention(); });
  async function applyRetention() {
    const days = +localStorage.getItem('aslRetention') || 0;
    if (days) try { await postJson('/api/history/purge', { days }); } catch (e) { /* hors ligne */ }
  }
  const pinState = () => { $('pinState').textContent = localStorage.getItem('aslPin') ? '🔒 Historique protégé par un code.' : 'Aucun code : l\'historique est accessible à toute personne utilisant ce poste.'; };
  pinState();
  $('btnPinSave').addEventListener('click', async () => {
    const v = $('pinSet').value.trim();
    if (!/^\d{4,}$/.test(v)) { $('pinState').textContent = 'Le code doit contenir au moins 4 chiffres.'; return; }
    localStorage.setItem('aslPin', await sha(v)); $('pinSet').value = ''; state.unlocked = false; pinState();
  });
  $('btnPinClear').addEventListener('click', () => { localStorage.removeItem('aslPin'); state.unlocked = false; pinState(); });
  $('btnPurgeAll').addEventListener('click', async () => {
    if (!confirm('Supprimer définitivement l\'historique de toutes vos consultations ? Les dossiers patients sont conservés.')) return;
    await postJson('/api/history/purge', { all: true }); state.session = null; localStorage.removeItem('aslConsult'); askPatient();
  });
  navigator.mediaDevices?.addEventListener?.('devicechange', () => { listDevices(); refreshHealth(); });

  // ------------------------------------------------------------------ vocabulaire médical (catégories du cahier des charges)
  // Chaque terme est relié aux glosses RÉELLES des modèles ; un terme sans signe est affiché « hors vocabulaire ».
  const CATS = [
    ['Symptoms', 'Symptômes', [['pain', 'PAIN'], ['headache', 'HEADACHE'], ['fever', null], ['dizziness', 'DIZZY'], ['cough', 'COUGH'], ['nausea', null], ['vomiting', 'VOMIT'], ['sore throat', 'SORE THROAT'], ['infection', 'INFECTION'], ['cold', 'COLD'], ['sick', 'sick'], ['hurt (owie)', 'owie'], ['sleepy', 'sleepy'], ['thirsty', 'thirsty']]],
    ['Body Parts', 'Parties du corps', [['head', 'head'], ['chest', null], ['stomach', null], ['arm', 'arm'], ['leg', null], ['back', null], ['eye', 'eye'], ['ear', 'ear'], ['nose', 'nose'], ['mouth', 'mouth'], ['tooth', 'TOOTH'], ['tongue', 'tongue'], ['finger', 'finger'], ['feet', 'feet']]],
    ['Medical Staff', 'Personnel médical', [['doctor', 'DOCTOR'], ['nurse', 'NURSE'], ['surgeon', null]]],
    ['Medical Facilities', 'Établissements', [['hospital', 'HOSPITAL'], ['pharmacy', null], ['emergency room', null]]],
    ['Medication', 'Traitements', [['medicine', 'MEDICINE'], ['injection', null], ['treatment', null], ['prescription', null], ['surgery', 'SURGERY']]],
    ['Emergency', 'Urgence', [['help', 'HELP'], ['bleeding (blood)', 'BLOOD'], ['breathing difficulty', null], ['severe pain (pain)', 'PAIN'], ['fall', 'fall'], ['cut', 'cut']]],
    ['Consultation', 'Consultation', [['where', 'where'], ['why', 'why'], ['who', 'who'], ['yes', 'yes'], ['no', 'no'], ['please', 'please'], ['thank you', 'thankyou'], ['now', 'now'], ['later', 'later'], ['yesterday', 'yesterday'], ['tomorrow', 'tomorrow'], ['before', 'before'], ['after', 'after'], ['better', 'better'], ['wait', 'wait'], ['finish', 'finish'], ['drink', 'drink'], ['water', 'water'], ['sleep', 'sleep']]],
  ];
  function renderVocabCats(reco, anim) {
    $('vocabCats').innerHTML = CATS.map(([en, fr, terms]) => {
      const nOk = terms.filter(([, g]) => g && (anim.has(g) || reco.has(g))).length;
      return `<section class="card"><h3>${esc(en)} <span class="sub">${esc(fr)} · ${nOk}/${terms.length} couverts</span></h3><div class="vocab">` + terms.map(([w, g]) => {
        if (!g || !(anim.has(g) || reco.has(g))) return `<span class="pill missing" data-g="${esc(w)}" title="Pas de signe dans les données : épeler (fingerspelling) ou reformuler avec l'IA">${esc(w)}</span>`;
        const a = anim.has(g), r = reco.has(g);
        return a ? `<button class="pill ${r ? 'anim' : 'animonly'}" data-g="${esc(g)}" title="${r ? 'Reconnu par la caméra et animé' : 'Animé (non reconnu par la caméra)'} : cliquer pour voir l'avatar">${esc(w)}</button>`
          : `<span class="pill" data-g="${esc(g)}" title="Reconnu par la caméra uniquement">${esc(w)}</span>`;
      }).join('') + '</div></section>';
    }).join('');
    $('vocabCats').querySelectorAll('button.pill').forEach((b) => b.addEventListener('click', () => playSign(b.dataset.g)));
  }
  const PHRASES = {
    doctor: ['Where does it hurt?', 'Do you have a fever?', 'Are you taking any medication?', 'When did the pain start?', 'Do you have a headache?', 'Do you feel dizzy?', 'Are you vomiting?', 'The nurse will help you.', 'You need to go to the hospital.', 'Take this medicine tomorrow morning.'],
    patient: ['I have a headache.', 'I feel dizzy.', 'I need help.', 'I have pain.', 'I have a cough.', 'My tooth hurts.', 'I am thirsty.', 'Thank you.'],
  };
  function signPhrase(t) { go('avatar'); $('enText').value = t; translateEn(); }
  function readPhrase(t) {
    go('asl'); speak(t);
    $('englishOut').innerHTML = `${esc(t)}<span class="gl">Phrase préconfigurée choisie par le patient, lue à voix haute</span>`;
    addHistory('patient', 'Phrase préconfigurée', '(phrase choisie)', t);
  }
  $('phraseList').innerHTML = [['doctor', 'Questions et consignes du soignant'], ['patient', 'Réponses du patient']].map(([k, title]) =>
    `<div class="phrase-group"><h4>${title}</h4>` + PHRASES[k].map((t) => `<div class="phrase"><span>${esc(t)}</span><button class="mini" data-t="${esc(t)}" data-act="sign">▶ Signer</button><button class="mini" data-t="${esc(t)}" data-act="read">🔊 Lire</button></div>`).join('') + '</div>').join('');
  $('phraseList').querySelectorAll('button').forEach((b) => b.addEventListener('click', () => (b.dataset.act === 'sign' ? signPhrase : readPhrase)(b.dataset.t)));
  $('quickDoctor').innerHTML = PHRASES.doctor.slice(0, 6).map((t) => `<button class="mini" data-t="${esc(t)}">${esc(t)}</button>`).join('');
  $('quickDoctor').querySelectorAll('button').forEach((b) => b.addEventListener('click', () => signPhrase(b.dataset.t)));

  // ------------------------------------------------------------------ connexion du médecin + patient (étape obligatoire)
  function showGate(step) {
    $('gate').hidden = false; $('appRoot').hidden = true;
    $('stepLogin').hidden = step !== 'login'; $('stepPatient').hidden = step !== 'patient';
    $('stLogin').className = step === 'login' ? 'on' : 'done'; $('stPatient').className = step === 'patient' ? 'on' : '';
  }
  function showLogin(msg) {
    if (state.stream) stopCamera();
    state.doctor = state.patient = state.consultation = state.session = null; state.unlocked = false;
    $('logErr').textContent = msg || ''; $('logPass').value = '';
    showGate('login'); $('logUser').focus();
  }
  $('toRegister').addEventListener('click', () => { $('loginForm').hidden = true; $('regForm').hidden = false; $('regName').focus(); });
  $('toLogin').addEventListener('click', () => { $('regForm').hidden = true; $('loginForm').hidden = false; });
  $('loginForm').addEventListener('submit', async (e) => {
    e.preventDefault(); $('logErr').textContent = '';
    const r = await postJson('/api/auth/login', { username: $('logUser').value, password: $('logPass').value });
    $('logPass').value = '';
    if (!r.ok) { $('logErr').textContent = r.reason; return; }
    state.doctor = r.doctor; askPatient();
  });
  $('regForm').addEventListener('submit', async (e) => {
    e.preventDefault(); $('regErr').textContent = '';
    if ($('regPass').value !== $('regPass2').value) { $('regErr').textContent = 'Les deux mots de passe diffèrent.'; return; }
    const r = await postJson('/api/auth/register', { name: $('regName').value, specialty: $('regSpec').value, username: $('regUser').value, password: $('regPass').value });
    $('regPass').value = $('regPass2').value = '';
    if (!r.ok) { $('regErr').textContent = r.reason; return; }
    state.doctor = r.doctor; $('regForm').hidden = true; $('loginForm').hidden = false; askPatient();
  });

  let patientsCache = [], chosen = null;
  const ptMode = () => document.querySelector('input[name=ptmode]:checked').value;
  document.querySelectorAll('input[name=ptmode]').forEach((r) => r.addEventListener('change', () => {
    $('ptExisting').hidden = ptMode() !== 'existing'; $('ptForm').hidden = ptMode() !== 'new'; $('ptErr').textContent = '';
    syncChosen();
  }));
  function syncChosen() {
    const show = ptMode() === 'existing' && chosen;
    $('ptChosen').hidden = !show; $('ptChosen').innerHTML = show ? patientCard(chosen) : '';
  }
  function renderPatients() {
    const q = $('ptSearch').value.trim().toLowerCase();
    const list = patientsCache.filter((p) => !q || `${p.last_name} ${p.first_name} ${p.file_number}`.toLowerCase().includes(q));
    $('ptList').innerHTML = list.map((p) => `<li><button class="ptrow${chosen?.id === p.id ? ' sel' : ''}" data-id="${esc(p.id)}"><b>${esc(p.last_name.toUpperCase())} ${esc(p.first_name)}</b>
      <span>${age(p.birth_date)} ans${p.file_number ? ' · dossier ' + esc(p.file_number) : ''} · ${p.n_consultations} consultation${p.n_consultations > 1 ? 's' : ''}${p.last ? ' · dernière ' + esc(p.last.slice(0, 10)) : ''}</span></button></li>`).join('')
      || `<li class="hint">${patientsCache.length ? 'Aucun patient ne correspond.' : 'Aucun patient enregistré : choisissez « Nouveau patient ».'}</li>`;
    $('ptList').querySelectorAll('.ptrow').forEach((b) => b.addEventListener('click', () => { chosen = patientsCache.find((p) => p.id === b.dataset.id); renderPatients(); syncChosen(); }));
  }
  $('ptSearch').addEventListener('input', renderPatients);
  async function askPatient() {
    if (state.stream) stopCamera();
    showGate('patient');
    $('gateDoctor').textContent = state.doctor ? `Connecté : ${state.doctor.name}${state.doctor.specialty ? ' · ' + state.doctor.specialty : ''}` : '';
    const r = await api('/api/patients'); if (!r.ok) return;
    patientsCache = r.patients; chosen = null; $('ptReason').value = ''; $('ptErr').textContent = '';
    const mode = patientsCache.length ? 'existing' : 'new';
    document.querySelector(`input[name=ptmode][value=${mode}]`).checked = true;
    $('ptExisting').hidden = mode !== 'existing'; $('ptForm').hidden = mode !== 'new';
    renderPatients(); syncChosen();
  }
  $('btnStart').addEventListener('click', async () => {
    $('ptErr').textContent = '';
    let pt = chosen;
    if (ptMode() === 'existing' && !pt) { $('ptErr').textContent = 'Choisissez un patient dans la liste ou créez-en un.'; return; }
    if (!$('ptReason').value.trim()) { $('ptErr').textContent = 'Motif de consultation obligatoire.'; $('ptReason').focus(); return; }
    if (ptMode() === 'new') {
      const r = await postJson('/api/patients', { last_name: $('ptLast').value, first_name: $('ptFirst').value, birth_date: $('ptDob').value, sex: $('ptSex').value,
        phone: $('ptPhone').value, allergies: $('ptAllergies').value, history: $('ptHistory').value });
      if (!r.ok) { $('ptErr').textContent = r.reason; return; }
      // le dossier est créé : on le garde sélectionné (pas de doublon si la suite échoue)
      pt = chosen = r.patient; patientsCache.unshift({ ...r.patient, n_consultations: 0, last: '' }); $('ptForm').reset();
      document.querySelector('input[name=ptmode][value=existing]').checked = true;
      $('ptExisting').hidden = false; $('ptForm').hidden = true; renderPatients(); syncChosen();
    }
    if (!pt) { $('ptErr').textContent = 'Choisissez un patient dans la liste ou créez-en un.'; return; }
    const c = await postJson('/api/consultations', { patient: pt.id, reason: $('ptReason').value });
    if (!c.ok) { $('ptErr').textContent = c.reason; return; }
    enterConsultation(c.consultation, c.patient);
  });
  async function enterConsultation(c, pt) {
    state.consultation = c; state.patient = pt; state.session = state.viewSession = c.id; state.viewItems = null; state.history = [];
    localStorage.setItem('aslConsult', c.id);
    $('gate').hidden = true; $('appRoot').hidden = false;
    $('sessionId').textContent = c.id;
    $('profileBox').innerHTML = `<b>${esc(state.doctor.name)}</b>${state.doctor.specialty ? `<span>${esc(state.doctor.specialty)}</span>` : ''}`;
    $('consultBar').innerHTML = `<span class="cb-label">Patient</span><b>${esc(pt.last_name.toUpperCase())} ${esc(pt.first_name)}</b><span class="cb-sep">·</span><span>${esc(pt.file_number || '')}</span><span class="cb-sep">·</span><span>${age(pt.birth_date)} ans</span><span class="cb-sep">·</span><span class="cb-reason">${esc(c.reason)}</span>` + (pt.allergies ? `<span class="allergy-tag">⚠ ${esc(pt.allergies)}</span>` : '');
    $('accountBox').innerHTML = `<p><b>${esc(state.doctor.name)}</b></p><p class="hint">Identifiant : ${esc(state.doctor.username)}${state.doctor.specialty ? ' · ' + esc(state.doctor.specialty) : ''}</p>`;
    $('patientBox').innerHTML = patientCard(pt, c);
    await applyRetention(); await loadHistory(); renderDashSession();
    go(location.hash.slice(1) || 'dashboard');
  }
  async function endConsultation() {
    if (state.consultation) await postJson('/api/consultations/end', { id: state.consultation.id });
    state.session = state.consultation = state.patient = null; localStorage.removeItem('aslConsult');
    askPatient();
  }
  async function logout() {
    if (state.stream) stopCamera();
    await postJson('/api/auth/logout', {});
    showLogin('Vous êtes déconnecté(e).');
  }
  $('btnGateLogout').addEventListener('click', logout);
  [$('btnLogout'), $('btnLogoutSide')].forEach((b) => b.addEventListener('click', () => { if (confirm('Se déconnecter ? La consultation reste enregistrée.')) logout(); }));

  (async function boot() {
    const me = await api('/api/auth/me');
    if (!me.ok) { showLogin(); return; }
    state.doctor = me.doctor;
    const cid = localStorage.getItem('aslConsult');
    if (cid) {
      const r = await api('/api/consultations?id=' + encodeURIComponent(cid));
      if (r.ok && !r.consultation.ended) { enterConsultation(r.consultation, r.patient); return; }
    }
    askPatient();
  })();

  listDevices();
  loadStatus();
})();
