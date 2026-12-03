/* Scanner — tout se passe dans le téléphone, rien n'est envoyé. */
{
const $ = s => document.querySelector(s);
const A4 = 297 / 210;
const AN = 480;            // petit côté de l'image d'analyse
const HOLD_MS = 800;       // immobilité demandée avant la prise
const SAME_PAGE = 0.82;    // au-delà : c'est une page déjà prise
const SKIN_MAX = 0.05;     // part de "peau" dans la page au-delà de laquelle on voit une main
const MOTION_MAX = 14;     // gros mouvement de toute l'image (le petit tremblement est toléré)
const DRIFT_MAX = 0.03;    // déplacement de la feuille depuis le début de l'immobilité

let cv = null;
const pages = [];          // {raw: Blob, out: Blob, url, rot, w, h}
let mode = 'color';

/* ---------- Chargement d'OpenCV ---------- */
function loadCV() {
  return new Promise((res, rej) => {
    const s = document.createElement('script');
    s.src = 'opencv.js'; s.async = true;
    s.onerror = () => rej(new Error('Impossible de charger le moteur d\'image'));
    s.onload = async () => {
      // attention : l'objet cv est "thenable" ; l'attendre avec await boucle sans fin.
      // On vérifie simplement qu'il est prêt (cv.Mat présent).
      const t0 = Date.now();
      while (!(window.cv && window.cv.Mat)) {
        if (Date.now() - t0 > 90000) return rej(new Error('Le moteur d\'image met trop de temps à démarrer'));
        await new Promise(r => setTimeout(r, 100));
      }
      res({ cv: window.cv });   // emballé : le renvoyer tel quel reboucle aussi
    };
    document.body.appendChild(s);
  });
}
loadCV().then(r => {
  cv = r.cv;
  PageDetector.init(cv);
  $('#start').disabled = false;
  $('#loadmsg').textContent = '';
}).catch(e => { $('#loadmsg').textContent = ''; $('#err').textContent = e.message; });

if ('serviceWorker' in navigator) navigator.serviceWorker.register('sw.js').catch(() => {});

/* ---------- Petites aides ---------- */
const show = id => { document.querySelectorAll('.screen').forEach(s => s.classList.toggle('on', s.id === id)); };
function ask(text, okLabel = 'OK', cancel = true) {
  return new Promise(r => {
    $('#mtext').textContent = text; $('#mok').textContent = okLabel;
    $('#mno').style.display = cancel ? '' : 'none';
    $('#modal').classList.add('on');
    $('#mok').onclick = () => { $('#modal').classList.remove('on'); r(true); };
    $('#mno').onclick = () => { $('#modal').classList.remove('on'); r(false); };
  });
}
let audio = null;
function beep() {
  try {
    if (!audio) return;
    const o = audio.createOscillator(), g = audio.createGain();
    o.frequency.value = 1320; g.gain.value = 0.15;
    o.connect(g); g.connect(audio.destination);
    o.start(); g.gain.exponentialRampToValueAtTime(0.001, audio.currentTime + 0.12); o.stop(audio.currentTime + 0.13);
  } catch (e) {}
  if (navigator.vibrate) navigator.vibrate(40);
}
const toBlob = (canvas, q = 0.88) => new Promise(r => canvas.toBlob(r, 'image/jpeg', q));
async function blobToMat(blob) {
  const bmp = await createImageBitmap(blob);
  const c = document.createElement('canvas'); c.width = bmp.width; c.height = bmp.height;
  c.getContext('2d').drawImage(bmp, 0, 0); bmp.close && bmp.close();
  const m = cv.imread(c); c.width = c.height = 0;
  return m;
}
async function matToBlob(m, q) {
  const c = document.createElement('canvas'); cv.imshow(c, m);
  const b = await toBlob(c, q); c.width = c.height = 0; return b;
}

/* ---------- Vision : trouver la feuille ---------- */
function orderQuad(p) {
  const s = p.map(q => q.x + q.y), d = p.map(q => q.y - q.x);
  const pick = (arr, f) => p[arr.indexOf(f(...arr))];
  return [pick(s, Math.min), pick(d, Math.min), pick(s, Math.max), pick(d, Math.max)];
}
function findPage(rgba, prev) { return PageDetector.detect(rgba, prev); }   // détecteur v2 (detect.js)
const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
function touchesBorder(q, W, H, m = 2) {
  return q.filter(p => p.x < m || p.y < m || p.x > W - 1 - m || p.y > H - 1 - m).length >= 2;
}
function outSize(q, outW) {
  const w = Math.max(dist(q[0], q[1]), dist(q[3], q[2])), h = Math.max(dist(q[0], q[3]), dist(q[1], q[2]));
  const portrait = h >= w;
  let r = portrait ? h / w : w / h;
  if (Math.abs(r - A4) / A4 < 0.12) r = A4;   // feuille A4 : on rectifie aux vraies proportions
  return portrait ? [outW, Math.round(outW * r)] : [Math.round(outW * r), outW];
}
function warp(src, q, W, H) {
  const s = cv.matFromArray(4, 1, cv.CV_32FC2, q.flatMap(p => [p.x, p.y]));
  const d = cv.matFromArray(4, 1, cv.CV_32FC2, [0, 0, W, 0, W, H, 0, H]);
  const M = cv.getPerspectiveTransform(s, d), out = new cv.Mat();
  cv.warpPerspective(src, out, M, new cv.Size(W, H), cv.INTER_LINEAR, cv.BORDER_REPLICATE);
  s.delete(); d.delete(); M.delete();
  return out;
}
/* mesures sur la page redressée en petit : empreinte, main, netteté */
function measure(rgba, q) {
  const [w, h] = outSize(q, 150);
  const small = warp(rgba, q, w, h);
  const g = new cv.Mat(), t = new cv.Mat(), ycc = new cv.Mat(), rgb = new cv.Mat(), skin = new cv.Mat();
  cv.cvtColor(small, g, cv.COLOR_RGBA2GRAY);
  // empreinte 24x34 centrée-réduite (orientation : toujours en portrait)
  if (w > h) cv.rotate(g, g, cv.ROTATE_90_CLOCKWISE);
  cv.resize(g, t, new cv.Size(24, 34), 0, 0, cv.INTER_AREA);
  const v = Float32Array.from(t.data); let mean = 0; v.forEach(x => mean += x); mean /= v.length;
  let n = 0; for (let i = 0; i < v.length; i++) { v[i] -= mean; n += v[i] * v[i]; } n = Math.sqrt(n) + 1e-6;
  for (let i = 0; i < v.length; i++) v[i] /= n;
  cv.cvtColor(small, rgb, cv.COLOR_RGBA2RGB); cv.cvtColor(rgb, ycc, cv.COLOR_RGB2YCrCb);
  const lo = new cv.Mat(ycc.rows, ycc.cols, ycc.type(), [40, 138, 80, 0]), hi = new cv.Mat(ycc.rows, ycc.cols, ycc.type(), [255, 175, 125, 0]);
  cv.inRange(ycc, lo, hi, skin);
  const skinFrac = cv.countNonZero(skin) / (skin.rows * skin.cols);
  [small, g, t, ycc, rgb, skin, lo, hi].forEach(m => m.delete());
  return { sig: v, skin: skinFrac };
}
/* comparaison par points caractéristiques (ORB) : reconnaît une même feuille même recadrée ou tournée */
function features(rgba, q) {
  const [w, h] = outSize(q, 360);
  const pg = warp(rgba, q, w, h), g = new cv.Mat();
  cv.cvtColor(pg, g, cv.COLOR_RGBA2GRAY); pg.delete();
  const orb = new cv.ORB(1500), kp = new cv.KeyPointVector(), des = new cv.Mat(), none = new cv.Mat();
  orb.detectAndCompute(g, none, kp, des);
  const pts = []; for (let i = 0; i < kp.size(); i++) { const k = kp.get(i).pt; pts.push(k.x, k.y); }
  [g, orb, kp, none].forEach(m => m.delete());
  return { des, pts };
}
function samePage(a, b) {
  if (!a || !b || a.des.rows < 40 || b.des.rows < 40) return false;
  const bf = new cv.BFMatcher(cv.NORM_HAMMING, false), mm = new cv.DMatchVectorVector();
  bf.knnMatch(a.des, b.des, mm, 2);
  const src = [], dst = [];
  for (let i = 0; i < mm.size(); i++) {
    const m = mm.get(i);
    if (m.size() === 2 && m.get(0).distance < 0.75 * m.get(1).distance) {
      const x = m.get(0); src.push(a.pts[x.queryIdx * 2], a.pts[x.queryIdx * 2 + 1]); dst.push(b.pts[x.trainIdx * 2], b.pts[x.trainIdx * 2 + 1]);
    }
  }
  bf.delete(); mm.delete();
  if (src.length / 2 < 25) return false;
  const S = cv.matFromArray(src.length / 2, 1, cv.CV_32FC2, src), D = cv.matFromArray(dst.length / 2, 1, cv.CV_32FC2, dst), inl = new cv.Mat();
  const H = cv.findHomography(S, D, cv.RANSAC, 6, inl);
  const n = inl.rows ? cv.countNonZero(inl) : 0;
  if (window.__trace) window.__trace.push(['orb', src.length / 2, n]);
  [S, D, inl, H].forEach(m => m.delete());
  return n >= 35;
}
const sim = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };

/* ---------- Amélioration façon scanner ---------- */
function enhance(src, m) {           // src RGBA -> nouveau Mat RGBA
  const out = new cv.Mat();
  if (m === 'raw') { src.copyTo(out); return out; }
  const k = Math.max(1, src.cols / 1240), f = 0.25;
  const rgb = new cv.Mat(), small = new cv.Mat(), bg = new cv.Mat();
  const ks = Math.max(3, Math.round(25 * k * f) | 1), ker = cv.Mat.ones(ks, ks, cv.CV_8U);
  cv.cvtColor(src, rgb, cv.COLOR_RGBA2RGB);
  // éclairage estimé sur une copie réduite (rapide), puis remis à la taille
  cv.resize(rgb, small, new cv.Size(0, 0), f, f, cv.INTER_AREA);
  cv.morphologyEx(small, small, cv.MORPH_CLOSE, ker);
  cv.GaussianBlur(small, small, new cv.Size(0, 0), 15 * k * f);
  cv.resize(small, bg, new cv.Size(rgb.cols, rgb.rows), 0, 0, cv.INTER_LINEAR);
  if (m === 'bw') {
    const g = new cv.Mat(), gb = new cv.Mat(), nrm = new cv.Mat();
    cv.cvtColor(rgb, g, cv.COLOR_RGB2GRAY); cv.cvtColor(bg, gb, cv.COLOR_RGB2GRAY);
    cv.divide(g, gb, nrm, 255);
    cv.adaptiveThreshold(nrm, nrm, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY, Math.round(31 * k) | 1, 18);
    cv.cvtColor(nrm, out, cv.COLOR_GRAY2RGBA);
    [g, gb, nrm].forEach(x => x.delete());
  } else {
    const d = new cv.Mat(), bl = new cv.Mat();
    cv.divide(rgb, bg, d, 255);                       // fond -> blanc, ombres et teinte effacées
    // niveaux : tout ce qui est au-dessus de 215 devient blanc (efface le texte du verso vu en transparence),
    // et les encres sont assombries
    d.convertTo(d, -1, 255 / 180, -35 * 255 / 180);
    cv.GaussianBlur(d, bl, new cv.Size(0, 0), 1.5 * k);
    cv.addWeighted(d, 1.6, bl, -0.6, 0, d);           // netteté
    cv.cvtColor(d, out, cv.COLOR_RGB2RGBA);
    [d, bl].forEach(x => x.delete());
  }
  [rgb, small, bg, ker].forEach(x => x.delete());
  return out;
}

/* ---------- Ajout d'une page (caméra ou photo importée) ---------- */
function warpPage(src, quad) {                // photo entière (Mat RGBA) + coins -> page redressée
  if (!quad) return src.clone();
  const pw = Math.max(dist(quad[0], quad[1]), dist(quad[3], quad[2])), ph = Math.max(dist(quad[0], quad[3]), dist(quad[1], quad[2]));
  const outW = Math.round(Math.min(2480, Math.max(1240, Math.min(pw, ph))));
  const [W, H] = outSize(quad, outW);
  const wp = warp(src, quad, W, H);
  const m = Math.round(0.006 * Math.min(W, H));    // on rogne le liseré de fond
  const raw = wp.roi(new cv.Rect(m, m, W - 2 * m, H - 2 * m)).clone(); wp.delete();
  return raw;
}
async function buildPage(p, src) {             // (re)calcule la page à partir de la photo et des coins
  const ownSrc = !src;
  if (ownSrc) src = await blobToMat(p.photo);
  const raw = warpPage(src, p.quad);
  if (ownSrc) src.delete();
  const out = enhance(raw, mode);
  p.raw = await matToBlob(raw, 0.92); p.out = await matToBlob(out, 0.88);
  p.w = out.cols; p.h = out.rows;
  raw.delete(); out.delete();
  if (p.url) URL.revokeObjectURL(p.url);
  p.url = URL.createObjectURL(p.out);
}
async function addPage(fullCanvas, quad) {      // quad en coordonnées de fullCanvas, ou null
  const p = { rot: 0, quad: quad ? quad.map(q => ({ x: q.x, y: q.y })) : null,
              photo: await toBlob(fullCanvas, 0.9), pw: fullCanvas.width, ph: fullCanvas.height };
  const src = cv.imread(fullCanvas);
  await buildPage(p, src);
  src.delete();
  pages.push(p);
  updateCount();
  return p;
}
function updateCount() {
  $('#count').textContent = pages.length;
  const last = pages[pages.length - 1];
  $('#thumbBtn').style.backgroundImage = last ? `url(${last.url})` : '';
}

/* ---------- Caméra et capture automatique ---------- */
const video = $('#video'), overlay = $('#overlay'), octx = overlay.getContext('2d');
const work = document.createElement('canvas'), wctx = work.getContext('2d', { willReadFrequently: true });
const full = document.createElement('canvas'), fctx = full.getContext('2d');
let stream = null, running = false, auto = true, busy = false, wake = null;
let prevGray = null, prevQuad = null, anchor = null, dupAnchor = null, badRun = 0, steadySince = 0, lastQuad = null, lastTick = 0, fps = 0;
const captured = [];        // {sig, feat} des pages prises (pour éviter les doublons)

async function startCamera() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: { ideal: 'environment' }, width: { ideal: 3840 }, height: { ideal: 2160 } }
    });
  } catch (e) {
    await ask('Pas d\'accès à la caméra. Autorise-la dans Réglages → Safari → Caméra, puis réessaie.', 'OK', false);
    return false;
  }
  video.srcObject = stream;
  await video.play().catch(() => {});
  await new Promise(r => video.videoWidth ? r() : video.onloadedmetadata = r);
  try { wake = await navigator.wakeLock.request('screen'); } catch (e) {}
  return true;
}
function stopCamera() {
  running = false;
  if (stream) stream.getTracks().forEach(t => t.stop());
  stream = null;
  if (wake) { wake.release().catch(() => {}); wake = null; }
}
function setStatus(t, cls = '') { const s = $('#status'); if (s.textContent !== t) s.textContent = t; s.className = cls; }

function drawOverlay(q, color, scale) {
  const r = overlay.getBoundingClientRect(), dpr = devicePixelRatio || 1;
  if (overlay.width !== Math.round(r.width * dpr)) { overlay.width = Math.round(r.width * dpr); overlay.height = Math.round(r.height * dpr); }
  octx.clearRect(0, 0, overlay.width, overlay.height);
  if (!q) return;
  // video en "contain" : on calcule la zone réellement affichée
  const vw = video.videoWidth, vh = video.videoHeight, k = Math.min(overlay.width / vw, overlay.height / vh);
  const ox = (overlay.width - vw * k) / 2, oy = (overlay.height - vh * k) / 2;
  octx.beginPath();
  q.forEach((p, i) => { const x = ox + p.x * scale * k, y = oy + p.y * scale * k; i ? octx.lineTo(x, y) : octx.moveTo(x, y); });
  octx.closePath();
  octx.fillStyle = color + '33'; octx.fill();
  octx.lineWidth = 4 * dpr; octx.strokeStyle = color; octx.lineJoin = 'round'; octx.stroke();
}

async function tick(now) {
  if (!running) return;
  requestAnimationFrame(tick);
  if (busy || now - lastTick < 110 || !video.videoWidth) return;
  fps = fps * 0.8 + (1000 / (now - lastTick)) * 0.2; lastTick = now;
  const vw = video.videoWidth, vh = video.videoHeight, sc = AN / Math.min(vw, vh);
  const w = Math.round(vw * sc), h = Math.round(vh * sc);
  if (work.width !== w) { work.width = w; work.height = h; }
  wctx.drawImage(video, 0, 0, w, h);
  const rgba = cv.imread(work), gray = new cv.Mat();
  cv.cvtColor(rgba, gray, cv.COLOR_RGBA2GRAY);
  let motion = 0;
  if (prevGray) { const d = new cv.Mat(); cv.absdiff(gray, prevGray, d); motion = cv.mean(d)[0]; d.delete(); prevGray.delete(); }
  prevGray = gray;
  const q = findPage(rgba, prevQuad && !touchesBorder(prevQuad, w, h) ? prevQuad : null);
  $('#info').textContent = `${vw}×${vh} · ${fps.toFixed(0)} img/s`;
  let color = '#ffffff', ready = false, bad = null;
  if (!q || touchesBorder(q, w, h)) {
    bad = [q ? 'Recule un peu : page coupée' : 'Cherche une page…', '', '#ffffff'];
  } else {
    const ms = measure(rgba, q);
    const drift = anchor ? Math.max(...q.map((p, i) => dist(p, anchor[i]))) / Math.hypot(w, h) : 0;
    if (dupAnchor && sim(dupAnchor, ms.sig) < SAME_PAGE) dupAnchor = null;   // la page a changé
    const dup = !!dupAnchor;      // la page qu'on vient de prendre (ou reconnue en double) est toujours là
    if (window.__trace) window.__trace.push([Math.round(now), +motion.toFixed(2), +drift.toFixed(4), +ms.skin.toFixed(3)]);
    if (ms.skin > SKIN_MAX) bad = ['Retire ta main', 'warn', '#ffcf4a'];
    else if (motion > MOTION_MAX || drift > DRIFT_MAX) bad = ['Ne bouge plus…', 'warn', '#ffcf4a'];
    else if (dup) { anchor = null; steadySince = 0; badRun = 0; setStatus('✓ Page déjà prise — tourne la page', 'ok'); color = '#3ddc84'; }
    else {
      badRun = 0; color = '#3ddc84';
      if (!anchor) { anchor = q; steadySince = now; }
      setStatus(auto ? 'Parfait, ne bouge pas…' : 'Prêt : appuie sur le bouton', 'ok');
      ready = auto && now - steadySince >= HOLD_MS;
      if (ready) {
        const feat = features(rgba, q);
        if (captured.some(c => samePage(feat, c.feat))) { feat.des.delete(); dupAnchor = ms.sig; }
        else { lastQuad = q; await capture(q, sc, ms.sig, feat); anchor = null; }
      }
    }
  }
  if (bad) {
    // un raté isolé (reflet, contour qui saute) ne remet pas le compteur à zéro
    if (++badRun >= 3) { anchor = null; dupAnchor = null; steadySince = 0; setStatus(bad[0], bad[1]); color = bad[2]; }
    else if (anchor) color = '#3ddc84';
  }
  prevQuad = q; lastQuad = q;
  drawOverlay(q, color, 1 / sc);
  rgba.delete();
}

async function capture(q, sc, sig, feat) {
  busy = true;
  try {
    const vw = video.videoWidth, vh = video.videoHeight;
    full.width = vw; full.height = vh;
    fctx.drawImage(video, 0, 0, vw, vh);
    const fq = q ? q.map(p => ({ x: p.x / sc, y: p.y / sc })) : null;
    $('#flash').classList.add('go'); requestAnimationFrame(() => requestAnimationFrame(() => $('#flash').classList.remove('go')));
    beep();
    const p = await addPage(full, fq);
    if (sig) { p.capt = { sig, feat }; captured.push(p.capt); dupAnchor = sig; } else if (feat) feat.des.delete();
    setStatus(`✓ Page ${pages.length} prise — tourne la page`, 'ok');
    steadySince = 0;
  } catch (e) {
    console.error(e); setStatus('Erreur de capture, réessaie', 'warn');
  } finally {
    full.width = full.height = 0;
    busy = false;
  }
}

$('#start').onclick = async () => {
  try { audio = audio || new (window.AudioContext || window.webkitAudioContext)(); audio.resume(); } catch (e) {}
  show('cam');
  if (!await startCamera()) { show('home'); return; }
  running = true; requestAnimationFrame(tick);
};
$('#shutter').onclick = async () => {
  if (busy || !video.videoWidth) return;
  const sc = AN / Math.min(video.videoWidth, video.videoHeight);
  const ok = lastQuad && !touchesBorder(lastQuad, work.width, work.height);
  let sig = null, feat = null;
  if (ok) { const r = cv.imread(work); sig = measure(r, lastQuad).sig; feat = features(r, lastQuad); r.delete(); }
  await capture(ok ? lastQuad : null, sc, sig, feat);
};
$('#autoBtn').onclick = e => { auto = !auto; e.currentTarget.classList.toggle('on', auto); e.currentTarget.textContent = auto ? 'Auto' : 'Manuel'; };
const toReview = () => { stopCamera(); renderReview(); show('review'); };
$('#doneBtn').onclick = toReview;
$('#thumbBtn').onclick = toReview;
$('#backCam').onclick = async () => {
  show('cam');
  if (!await startCamera()) { show('review'); return; }
  running = true; requestAnimationFrame(tick);
};
document.addEventListener('visibilitychange', async () => {
  if (document.visibilityState === 'visible' && running && !wake) { try { wake = await navigator.wakeLock.request('screen'); } catch (e) {} }
});

/* ---------- Import de photos ---------- */
$('#importPhotos').onchange = async e => {
  const files = [...e.target.files]; e.target.value = '';
  if (!files.length || !cv) return;
  $('#loadmsg').textContent = 'Traitement des photos…';
  for (const [i, f] of files.entries()) {
    $('#loadmsg').textContent = `Photo ${i + 1} sur ${files.length}…`;
    const bmp = await createImageBitmap(f);
    const k = Math.min(1, 4032 / Math.max(bmp.width, bmp.height));
    full.width = Math.round(bmp.width * k); full.height = Math.round(bmp.height * k);
    fctx.drawImage(bmp, 0, 0, full.width, full.height); bmp.close && bmp.close();
    const sc = AN / Math.min(full.width, full.height);
    work.width = Math.round(full.width * sc); work.height = Math.round(full.height * sc);
    wctx.drawImage(full, 0, 0, work.width, work.height);
    const r = cv.imread(work); const q = findPage(r); r.delete();
    const ok = q && !touchesBorder(q, work.width, work.height);
    await addPage(full, ok ? q.map(p => ({ x: p.x / sc, y: p.y / sc })) : null);
  }
  full.width = full.height = 0;
  $('#loadmsg').textContent = '';
  renderReview(); show('review');
};

/* ---------- Révision ---------- */
function defaultName() {
  const d = new Date(), z = n => String(n).padStart(2, '0');
  return `Scan ${d.getFullYear()}-${z(d.getMonth() + 1)}-${z(d.getDate())} ${z(d.getHours())}h${z(d.getMinutes())}`;
}
function renderReview() {
  $('#rtitle').textContent = pages.length ? `${pages.length} page${pages.length > 1 ? 's' : ''}` : 'Pages';
  if (!$('#name').value) $('#name').value = defaultName();
  const g = $('#grid'); g.textContent = '';
  if (!pages.length) { g.innerHTML = '<p class="empty">Aucune page pour l\'instant.</p>'; return; }
  pages.forEach((p, i) => {
    const c = document.createElement('div'); c.className = 'card';
    c.innerHTML = `<div class="pic"><img alt=""><span class="n"></span><span class="ed">Coins</span></div>
      <div class="acts"><button aria-label="Avant">◀</button><button aria-label="Tourner">↻</button><button aria-label="Après">▶</button><button aria-label="Supprimer">🗑</button></div>`;
    const img = c.querySelector('img');
    img.src = p.url; img.className = 'r' + p.rot; img.style.transform = `rotate(${p.rot}deg)`;
    c.querySelector('.n').textContent = i + 1;
    if (p.busy) c.querySelector('.pic').insertAdjacentHTML('beforeend', '<div class="busy">…</div>');
    c.querySelector('.pic').onclick = () => { if (!p.busy) openEditor(p); };
    const [prev, rot, next, del] = c.querySelectorAll('.acts button');
    prev.disabled = i === 0; next.disabled = i === pages.length - 1;
    prev.onclick = () => { [pages[i - 1], pages[i]] = [pages[i], pages[i - 1]]; renderReview(); };
    next.onclick = () => { [pages[i + 1], pages[i]] = [pages[i], pages[i + 1]]; renderReview(); };
    rot.onclick = () => { p.rot = (p.rot + 90) % 360; renderReview(); };
    del.onclick = async () => {
      if (!await ask(`Supprimer la page ${i + 1} ?`, 'Supprimer')) return;
      URL.revokeObjectURL(p.url); pages.splice(i, 1);
      if (p.capt) { const k = captured.indexOf(p.capt); if (k >= 0) captured.splice(k, 1); p.capt.feat && p.capt.feat.des.delete(); }
      updateCount(); renderReview();
    };
    g.appendChild(c);
  });
}
document.querySelectorAll('#modes button').forEach(b => b.onclick = async () => {
  if (b.dataset.m === mode) return;
  mode = b.dataset.m;
  document.querySelectorAll('#modes button').forEach(x => x.classList.toggle('on', x === b));
  pages.forEach(p => p.busy = true); renderReview();
  for (const p of pages) {
    const raw = await blobToMat(p.raw), out = enhance(raw, mode);
    const blob = await matToBlob(out, 0.88); raw.delete(); out.delete();
    URL.revokeObjectURL(p.url); p.out = blob; p.url = URL.createObjectURL(blob); p.busy = false;
    renderReview();
  }
  updateCount();
});

/* ---------- Réglage des coins ---------- */
let edit = null;     // {p, q (coins en px photo), img, k, ox, oy, drag}
const edCanvas = $('#edCanvas'), edCtx = edCanvas.getContext('2d'), loupe = $('#loupe'), lctx = loupe.getContext('2d');
async function openEditor(p) {
  const img = new Image(); img.src = URL.createObjectURL(p.photo); await img.decode();
  const q = p.quad ? p.quad.map(c => ({ ...c })) : defaultQuad(p);
  edit = { p, q, img, drag: -1 };
  show('editor'); layoutEditor();
}
function defaultQuad(p, m = 0) {
  const W = p.pw, H = p.ph, dx = W * m, dy = H * m;
  return [{ x: dx, y: dy }, { x: W - dx, y: dy }, { x: W - dx, y: H - dy }, { x: dx, y: H - dy }];
}
function layoutEditor() {
  if (!edit) return;
  const r = edCanvas.getBoundingClientRect(), dpr = devicePixelRatio || 1;
  edCanvas.width = Math.round(r.width * dpr); edCanvas.height = Math.round(r.height * dpr);
  const pad = 28 * dpr, W = edit.p.pw, H = edit.p.ph;
  edit.k = Math.min((edCanvas.width - 2 * pad) / W, (edCanvas.height - 2 * pad) / H);
  edit.ox = (edCanvas.width - W * edit.k) / 2; edit.oy = (edCanvas.height - H * edit.k) / 2;
  drawEditor();
}
const toScreen = c => ({ x: edit.ox + c.x * edit.k, y: edit.oy + c.y * edit.k });
function drawEditor() {
  const g = edCtx, e = edit, dpr = devicePixelRatio || 1;
  g.clearRect(0, 0, edCanvas.width, edCanvas.height);
  g.drawImage(e.img, e.ox, e.oy, e.p.pw * e.k, e.p.ph * e.k);
  const s = e.q.map(toScreen);
  // assombrit l'extérieur de la feuille
  g.save(); g.fillStyle = 'rgba(0,0,0,.45)'; g.beginPath();
  g.rect(0, 0, edCanvas.width, edCanvas.height);
  g.moveTo(s[0].x, s[0].y); for (let i = 3; i >= 0; i--) g.lineTo(s[i].x, s[i].y); g.closePath();
  g.fill('evenodd'); g.restore();
  g.lineWidth = 2.5 * dpr; g.strokeStyle = '#3ddc84';
  g.beginPath(); s.forEach((c, i) => i ? g.lineTo(c.x, c.y) : g.moveTo(c.x, c.y)); g.closePath(); g.stroke();
  s.forEach((c, i) => {
    g.beginPath(); g.arc(c.x, c.y, (i === e.drag ? 15 : 12) * dpr, 0, 7);
    g.fillStyle = i === e.drag ? 'rgba(61,220,132,.35)' : 'rgba(0,0,0,.35)'; g.fill();
    g.lineWidth = 3 * dpr; g.strokeStyle = '#3ddc84'; g.stroke();
  });
}
function drawLoupe(c, sx, sy) {
  const dpr = devicePixelRatio || 1, S = loupe.width, z = 3;
  const src = 46 / edit.k / z * dpr * 1.0;          // zone de la photo montrée
  lctx.clearRect(0, 0, S, S);
  lctx.save(); lctx.beginPath(); lctx.arc(S / 2, S / 2, S / 2 - 2, 0, 7); lctx.clip();
  const half = S / 2 / (edit.k * z);
  lctx.drawImage(edit.img, c.x - half, c.y - half, 2 * half, 2 * half, 0, 0, S, S);
  lctx.strokeStyle = '#3ddc84'; lctx.lineWidth = 2;
  lctx.beginPath(); lctx.moveTo(S / 2 - 12, S / 2); lctx.lineTo(S / 2 + 12, S / 2); lctx.moveTo(S / 2, S / 2 - 12); lctx.lineTo(S / 2, S / 2 + 12); lctx.stroke();
  lctx.restore();
  lctx.beginPath(); lctx.arc(S / 2, S / 2, S / 2 - 2, 0, 7); lctx.lineWidth = 3; lctx.strokeStyle = '#fff'; lctx.stroke();
  // la loupe se place au-dessus du doigt, sans sortir de l'écran
  const r = edCanvas.getBoundingClientRect();
  const L = loupe.getBoundingClientRect().width || 120;
  let lx = sx / dpr - L / 2, ly = sy / dpr - L - 60;
  if (ly < 10) ly = sy / dpr + 60;
  lx = Math.max(8, Math.min(r.width - L - 8, lx));
  loupe.style.transform = `translate(${lx}px, ${ly}px)`; loupe.style.display = 'block';
}
function edPoint(ev) {
  const r = edCanvas.getBoundingClientRect(), dpr = devicePixelRatio || 1;
  return { x: (ev.clientX - r.left) * dpr, y: (ev.clientY - r.top) * dpr };
}
edCanvas.addEventListener('pointerdown', ev => {
  if (!edit) return;
  const m = edPoint(ev), dpr = devicePixelRatio || 1;
  let best = -1, bd = 60 * dpr;
  edit.q.map(toScreen).forEach((c, i) => { const d = Math.hypot(c.x - m.x, c.y - m.y); if (d < bd) { bd = d; best = i; } });
  if (best < 0) return;
  edit.drag = best; edit.grab = { dx: m.x - toScreen(edit.q[best]).x, dy: m.y - toScreen(edit.q[best]).y };
  edCanvas.setPointerCapture(ev.pointerId); ev.preventDefault();
  drawEditor(); drawLoupe(edit.q[best], m.x - edit.grab.dx, m.y - edit.grab.dy);
});
edCanvas.addEventListener('pointermove', ev => {
  if (!edit || edit.drag < 0) return;
  const m = edPoint(ev), sx = m.x - edit.grab.dx, sy = m.y - edit.grab.dy;
  const c = { x: Math.max(0, Math.min(edit.p.pw, (sx - edit.ox) / edit.k)), y: Math.max(0, Math.min(edit.p.ph, (sy - edit.oy) / edit.k)) };
  edit.q[edit.drag] = c;
  drawEditor(); drawLoupe(c, toScreen(c).x, toScreen(c).y);
  ev.preventDefault();
});
const endDrag = () => { if (!edit) return; edit.drag = -1; loupe.style.display = 'none'; drawEditor(); };
edCanvas.addEventListener('pointerup', endDrag);
edCanvas.addEventListener('pointercancel', endDrag);
addEventListener('resize', layoutEditor);
$('#edFull').onclick = () => { edit.q = defaultQuad(edit.p); drawEditor(); };
$('#edAuto').onclick = async () => {
  // relance la détection automatique sur la photo
  const c = document.createElement('canvas'), sc = AN / Math.min(edit.p.pw, edit.p.ph);
  c.width = Math.round(edit.p.pw * sc); c.height = Math.round(edit.p.ph * sc);
  c.getContext('2d').drawImage(edit.img, 0, 0, c.width, c.height);
  const m = cv.imread(c), q = findPage(m); m.delete();
  if (q) { edit.q = q.map(p => ({ x: p.x / sc, y: p.y / sc })); drawEditor(); }
  else { $('#edAuto').textContent = 'Rien trouvé'; setTimeout(() => $('#edAuto').textContent = 'Auto', 1500); }
};
$('#edCancel').onclick = () => { URL.revokeObjectURL(edit.img.src); edit = null; show('review'); };
$('#edOk').onclick = async () => {
  const e = edit; $('#edOk').disabled = true; $('#edOk').textContent = '…';
  try {
    e.p.quad = PageDetector.orderQuad(e.q);
    await buildPage(e.p);
  } finally {
    $('#edOk').disabled = false; $('#edOk').textContent = 'Valider';
    URL.revokeObjectURL(e.img.src); edit = null;
    updateCount(); renderReview(); show('review');
  }
};

/* ---------- PDF ---------- */
async function pageJpeg(p) {
  const bmp = await createImageBitmap(p.out);
  const turn = p.rot % 180 !== 0, c = document.createElement('canvas');
  c.width = turn ? bmp.height : bmp.width; c.height = turn ? bmp.width : bmp.height;
  const x = c.getContext('2d');
  x.translate(c.width / 2, c.height / 2); x.rotate(p.rot * Math.PI / 180);
  x.drawImage(bmp, -bmp.width / 2, -bmp.height / 2); bmp.close && bmp.close();
  const url = c.toDataURL('image/jpeg', 0.85), w = c.width, h = c.height;
  c.width = c.height = 0;
  return { url, w, h };
}
$('#makePdf').onclick = async () => {
  if (!pages.length) return;
  const btn = $('#makePdf'), msg = $('#pdfmsg');
  btn.disabled = true;
  try {
    const { jsPDF } = window.jspdf;
    let doc = null;
    for (const [i, p] of pages.entries()) {
      msg.textContent = `Page ${i + 1} sur ${pages.length}…`;
      const im = await pageJpeg(p), land = im.w > im.h;
      const PW = land ? 297 : 210, PH = land ? 210 : 297;
      if (!doc) doc = new jsPDF({ unit: 'mm', format: 'a4', orientation: land ? 'l' : 'p', compress: true });
      else doc.addPage('a4', land ? 'l' : 'p');
      const k = Math.min(PW / im.w, PH / im.h), w = im.w * k, h = im.h * k;
      doc.addImage(im.url, 'JPEG', (PW - w) / 2, (PH - h) / 2, w, h, undefined, 'FAST');
    }
    const name = ($('#name').value.trim() || defaultName()).replace(/[\\/:*?"<>|]/g, '-') + '.pdf';
    const blob = doc.output('blob'), file = new File([blob], name, { type: 'application/pdf' });
    msg.textContent = `${name} · ${(blob.size / 1e6).toFixed(1)} Mo`;
    if (navigator.canShare && navigator.canShare({ files: [file] })) {
      try { await navigator.share({ files: [file], title: name }); return; }
      catch (e) { if (e.name === 'AbortError') return; }
    }
    const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = name;
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 60000);
  } catch (e) {
    console.error(e); msg.textContent = 'Erreur pendant la création du PDF';
  } finally { btn.disabled = false; }
};

window.__scanner = { openEditor: p => openEditor(p), findPage, touchesBorder, measure, get cv() { return cv; }, pages, get mode() { return mode; } };   // pour les tests
}
