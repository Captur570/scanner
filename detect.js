/* Détecteur de feuille v2 (port de detect_v2.py, validé sur banc d'essai : 82-85 % vs 30 % pour la v1).
   Candidats : masques "papier" + régions délimitées par les bords + quadrilatères formés de lignes droites.
   Choix : les 4 côtés doivent suivre un vrai bord, l'intérieur doit être du papier, proportions A4/lettre préférées.
   Les coins sont ensuite affinés sur les pixels de bord. */
const PageDetector = (() => {
  let cv;

  function orderQuad(p) {
    const s = p.map(q => q.x + q.y), d = p.map(q => q.y - q.x);
    const pick = (arr, f) => p[arr.indexOf(f(...arr))];
    return [pick(s, Math.min), pick(d, Math.min), pick(s, Math.max), pick(d, Math.max)];
  }
  const area = q => { let a = 0; for (let i = 0; i < 4; i++) { const p = q[i], n = q[(i + 1) % 4]; a += p.x * n.y - n.x * p.y; } return Math.abs(a) / 2; };
  function convex(q) {
    let sign = 0;
    for (let i = 0; i < 4; i++) {
      const a = q[i], b = q[(i + 1) % 4], c = q[(i + 2) % 4];
      const z = (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x);
      if (Math.abs(z) < 1e-6) return false;
      if (!sign) sign = Math.sign(z); else if (Math.sign(z) !== sign) return false;
    }
    return true;
  }

  function quadsFromMask(mask, minArea, out) {
    const cs = new cv.MatVector(), hier = new cv.Mat();
    cv.findContours(mask, cs, hier, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE);
    const list = [];
    for (let i = 0; i < cs.size(); i++) { const c = cs.get(i); list.push([cv.contourArea(c), i]); c.delete(); }
    list.sort((a, b) => b[0] - a[0]);
    for (const [a, i] of list.slice(0, 6)) {
      if (a < minArea) break;
      const hull = new cv.Mat(), c = cs.get(i);
      cv.convexHull(c, hull, false, true); c.delete();
      const per = cv.arcLength(hull, true);
      for (const eps of [0.015, 0.025, 0.04]) {
        const ap = new cv.Mat(); cv.approxPolyDP(hull, ap, eps * per, true);
        if (ap.rows === 4) {
          const pts = []; for (let k = 0; k < 4; k++) pts.push({ x: ap.data32S[k * 2], y: ap.data32S[k * 2 + 1] });
          ap.delete();
          const q = orderQuad(pts);
          if (convex(q)) { out.push(q); break; }
          continue;
        }
        ap.delete();
      }
      hull.delete();
    }
    cs.delete(); hier.delete();
  }

  function lineQuads(edges, W, H, minArea, out) {
    const segs = new cv.Mat();
    cv.HoughLinesP(edges, segs, 1, Math.PI / 180, 50, Math.round(0.15 * Math.min(W, H)), 12);
    const lines = [];     // [theta, rho, longueur]
    const d = segs.data32S;
    for (let s = 0; s < segs.rows; s++) {
      const x1 = d[s * 4], y1 = d[s * 4 + 1], x2 = d[s * 4 + 2], y2 = d[s * 4 + 3];
      let th = Math.atan2(y2 - y1, x2 - x1); th = ((th % Math.PI) + Math.PI) % Math.PI;
      const rho = -x1 * Math.sin(th) + y1 * Math.cos(th), ln = Math.hypot(x2 - x1, y2 - y1);
      let merged = false;
      for (const l of lines) {
        const dth = Math.min(Math.abs(l[0] - th), Math.PI - Math.abs(l[0] - th));
        const r2 = Math.abs(l[0] - th) < Math.PI / 2 ? rho : -rho;
        if (dth < 4 * Math.PI / 180 && Math.abs(l[1] - r2) < 8) { l[2] += ln; merged = true; break; }
      }
      if (!merged) lines.push([th, rho, ln]);
    }
    segs.delete();
    lines.sort((a, b) => b[2] - a[2]);
    const L = lines.slice(0, 12), n = L.length;
    const par = (a, b) => Math.min(Math.abs(a[0] - b[0]), Math.PI - Math.abs(a[0] - b[0]));
    const inter = (a, b) => {
      const n1x = -Math.sin(a[0]), n1y = Math.cos(a[0]), n2x = -Math.sin(b[0]), n2y = Math.cos(b[0]);
      const det = n1x * n2y - n1y * n2x;
      if (Math.abs(det) < 1e-3) return null;
      return { x: (a[1] * n2y - n1y * b[1]) / det, y: (n1x * b[1] - a[1] * n2x) / det };
    };
    const T12 = 12 * Math.PI / 180, T60 = 60 * Math.PI / 180;
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
      if (par(L[i], L[j]) > T12) continue;
      for (let k = 0; k < n; k++) for (let l = k + 1; l < n; l++) {
        if (k === i || k === j || l === i || l === j) continue;
        if (par(L[k], L[l]) > T12 || par(L[i], L[k]) < T60) continue;
        const pts = [inter(L[i], L[k]), inter(L[k], L[j]), inter(L[j], L[l]), inter(L[l], L[i])];
        if (pts.some(p => !p || p.x < -2 || p.y < -2 || p.x > W + 1 || p.y > H + 1)) continue;
        const q = orderQuad(pts);
        if (convex(q) && area(q) >= minArea) out.push(q);
      }
    }
  }

  // côté par côté : part des points sur un bord net avec contraste dedans/dehors
  function sideScores(q, E, Ld, W, H) {
    const c = { x: (q[0].x + q[1].x + q[2].x + q[3].x) / 4, y: (q[0].y + q[1].y + q[2].y + q[3].y) / 4 };
    const out = [];
    for (let i = 0; i < 4; i++) {
      const a = q[i], b = q[(i + 1) % 4], len = Math.hypot(b.x - a.x, b.y - a.y);
      if (len < 20) return [0, 0, 0, 0];
      let nx = -(b.y - a.y) / len, ny = (b.x - a.x) / len;
      if ((c.x - (a.x + b.x) / 2) * nx + (c.y - (a.y + b.y) / 2) * ny < 0) { nx = -nx; ny = -ny; }
      let ok = 0, tot = 0;
      for (let k = 0; k < 40; k++) {
        const t = 0.08 + 0.84 * k / 39, x = a.x + (b.x - a.x) * t, y = a.y + (b.y - a.y) * t;
        const xi = Math.round(x), yi = Math.round(y);
        if (xi < 2 || yi < 2 || xi >= W - 2 || yi >= H - 2) continue;
        tot++;
        let on = false;
        for (let dy = -2; dy <= 2 && !on; dy++) for (let dx = -2; dx <= 2; dx++) if (E[(yi + dy) * W + xi + dx]) { on = true; break; }
        if (!on) continue;
        const xi1 = Math.floor(x + nx * 5), yi1 = Math.floor(y + ny * 5), xo = Math.floor(x - nx * 5), yo = Math.floor(y - ny * 5);
        if (xi1 < 0 || yi1 < 0 || xo < 0 || yo < 0 || xi1 >= W || xo >= W || yi1 >= H || yo >= H) continue;
        if (Math.abs(Ld[yi1 * W + xi1] - Ld[yo * W + xo]) > 6) ok++;
      }
      out.push(tot >= 10 ? ok / tot : 0);
    }
    return out;
  }

  // juste à l'intérieur des côtés : le papier est lisse (même dans l'ombre) et peu coloré
  function insideQuality(q, G, C, W, H) {
    const c = { x: (q[0].x + q[1].x + q[2].x + q[3].x) / 4, y: (q[0].y + q[1].y + q[2].y + q[3].y) / 4 };
    const gs = [], cs = [];
    for (let i = 0; i < 4; i++) {
      const a = q[i], b = q[(i + 1) % 4], len = Math.hypot(b.x - a.x, b.y - a.y);
      if (len < 20) return 0;
      let nx = -(b.y - a.y) / len, ny = (b.x - a.x) / len;
      if ((c.x - (a.x + b.x) / 2) * nx + (c.y - (a.y + b.y) / 2) * ny < 0) { nx = -nx; ny = -ny; }
      for (let k = 0; k < 24; k++) {
        const t = 0.1 + 0.8 * k / 23;
        for (const dd of [8, 14]) {
          const xi = Math.floor(a.x + (b.x - a.x) * t + nx * dd), yi = Math.floor(a.y + (b.y - a.y) * t + ny * dd);
          if (xi >= 0 && yi >= 0 && xi < W && yi < H) { gs.push(G[yi * W + xi]); cs.push(C[yi * W + xi]); }
        }
      }
    }
    if (gs.length < 40) return 0;
    const med = arr => { arr.sort((x, y) => x - y); return arr[arr.length >> 1]; };
    const cl = v => Math.max(0, Math.min(1, v));
    return cl(1 - med(gs) / 14) * cl(1 - med(cs) / 40);
  }

  function aspectPrior(q) {
    const d = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
    const w = (d(q[0], q[1]) + d(q[3], q[2])) / 2, h = (d(q[0], q[3]) + d(q[1], q[2])) / 2;
    const r = Math.max(w, h) / Math.max(1, Math.min(w, h));
    const dd = Math.min(Math.abs(r - 1.414), Math.abs(r - 1.294));
    return Math.exp(-((dd / 0.15) ** 2));
  }

  // coins affinés : droite ajustée (moindres carrés robustes) sur les pixels de bord proches de chaque côté
  function refine(q, E, W, H) {
    const ex = [], ey = [];
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (E[y * W + x]) { ex.push(x); ey.push(y); }
    const lines = [];
    for (let i = 0; i < 4; i++) {
      const a = q[i], b = q[(i + 1) % 4], L = Math.hypot(b.x - a.x, b.y - a.y);
      const dx = (b.x - a.x) / L, dy = (b.y - a.y) / L, nx = -dy, ny = dx;
      let px = [], py = [];
      for (let k = 0; k < ex.length; k++) {
        const rx = ex[k] - a.x, ry = ey[k] - a.y, al = rx * dx + ry * dy, ac = rx * nx + ry * ny;
        if (Math.abs(ac) < 4 && al > 0.05 * L && al < 0.95 * L) { px.push(ex[k]); py.push(ey[k]); }
      }
      let line = { x: a.x, y: a.y, vx: dx, vy: dy };
      for (let it = 0; it < 3 && px.length >= 15; it++) {
        let mx = 0, my = 0; for (let k = 0; k < px.length; k++) { mx += px[k]; my += py[k]; } mx /= px.length; my /= px.length;
        let sxx = 0, sxy = 0, syy = 0;
        for (let k = 0; k < px.length; k++) { const u = px[k] - mx, v = py[k] - my; sxx += u * u; sxy += u * v; syy += v * v; }
        const th = 0.5 * Math.atan2(2 * sxy, sxx - syy);
        line = { x: mx, y: my, vx: Math.cos(th), vy: Math.sin(th) };
        const keepX = [], keepY = [];       // on écarte les points trop loin (texte, bruit)
        for (let k = 0; k < px.length; k++) if (Math.abs((px[k] - mx) * -line.vy + (py[k] - my) * line.vx) < 1.5) { keepX.push(px[k]); keepY.push(py[k]); }
        if (keepX.length < 15) break;
        px = keepX; py = keepY;
      }
      lines.push(line);
    }
    const out = [];
    for (let i = 0; i < 4; i++) {
      const l1 = lines[(i + 3) % 4], l2 = lines[i];
      const det = l1.vx * -l2.vy - (-l2.vx) * l1.vy;
      if (Math.abs(det) < 1e-6) { out.push(q[i]); continue; }
      const t = ((l2.x - l1.x) * -l2.vy - (-l2.vx) * (l2.y - l1.y)) / det;
      const p = { x: l1.x + l1.vx * t, y: l1.y + l1.vy * t };
      out.push(Math.hypot(p.x - q[i].x, p.y - q[i].y) < 15 ? p : q[i]);
    }
    return out;
  }

  function detect(rgba, prev) {
    const W = rgba.cols, H = rgba.rows, minArea = 0.10 * W * H, N = W * H;
    const keep = [];
    const M = () => { const m = new cv.Mat(); keep.push(m); return m; };
    try {
      const rgb = M(), blur = M(), lab = M(), ch = new cv.MatVector(); keep.push(ch);
      cv.cvtColor(rgba, rgb, cv.COLOR_RGBA2RGB);
      cv.GaussianBlur(rgb, blur, new cv.Size(5, 5), 0);
      cv.cvtColor(blur, lab, cv.COLOR_RGB2Lab);
      cv.split(lab, ch);
      const L = ch.get(0), A = ch.get(1), B = ch.get(2); keep.push(L, A, B);
      const af = M(), bf = M(), chroma = M(), chroma8 = M();
      A.convertTo(af, cv.CV_32F, 1, -128); B.convertTo(bf, cv.CV_32F, 1, -128);
      cv.magnitude(af, bf, chroma);
      chroma.convertTo(chroma8, cv.CV_8U, 6, 0);
      const gx = M(), gy = M(), grad = M();
      cv.Sobel(L, gx, cv.CV_32F, 1, 0, 3); cv.Sobel(L, gy, cv.CV_32F, 0, 1, 3);
      cv.magnitude(gx, gy, grad);
      const G = grad.data32F, C = chroma.data32F, Ld = L.data;
      // médiane de la luminosité
      const hist = new Uint32Array(256); for (let i = 0; i < N; i++) hist[Ld[i]]++;
      let med = 0; for (let acc = 0; med < 255; med++) { acc += hist[med]; if (acc >= N / 2) break; }

      const e1 = M(), e2 = M(), e3 = M(), edges = M();
      cv.Canny(L, e1, 0.2 * med, 0.4 * med);
      cv.Canny(chroma8, e2, 30, 80);
      cv.Canny(L, e3, 8, 24);
      cv.bitwise_or(e1, e2, edges); cv.bitwise_or(edges, e3, edges);
      let genEdges = edges;
      if (cv.countNonZero(e3) / N > 0.08) {          // fond granuleux : 2e jeu de bords sur image lissée
        const ls = M(), e4 = M(); genEdges = M();
        cv.GaussianBlur(L, ls, new cv.Size(0, 0), 2.2);
        cv.Canny(ls, e4, 8, 24);
        cv.bitwise_or(e1, e2, genEdges); cv.bitwise_or(genEdges, e4, genEdges);
      }
      const E = edges.data;
      // le gradient de Python est divisé par 4
      const G4 = new Float32Array(N); for (let i = 0; i < N; i++) G4[i] = G[i] / 4;

      const generate = ge => {
        const cands = [];
        // A) masques "papier" : clair + peu coloré
        const tmp = M(), otsu = cv.threshold(L, tmp, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU);
        const low = M(); cv.threshold(chroma, low, 14, 255, cv.THRESH_BINARY_INV); low.convertTo(low, cv.CV_8U);
        const k5 = cv.Mat.ones(5, 5, cv.CV_8U), k15 = cv.Mat.ones(15, 15, cv.CV_8U), k3 = cv.Mat.ones(3, 3, cv.CV_8U), k25 = cv.Mat.ones(25, 25, cv.CV_8U);
        keep.push(k5, k15, k3, k25);
        for (const t of [...new Set([Math.round(otsu), 120, 150, 180, 200])].sort((a, b) => a - b)) {
          const m = M(); cv.threshold(L, m, t - 1, 255, cv.THRESH_BINARY);
          cv.bitwise_and(m, low, m);
          cv.morphologyEx(m, m, cv.MORPH_OPEN, k5);
          cv.morphologyEx(m, m, cv.MORPH_CLOSE, k15);
          quadsFromMask(m, minArea, cands);
        }
        // B) régions délimitées par les bords
        const inv = M(), labels = M(), stats = M(), cent = M();
        cv.dilate(ge, inv, k3); cv.bitwise_not(inv, inv);
        cv.morphologyEx(inv, inv, cv.MORPH_OPEN, k3);
        const n = cv.connectedComponentsWithStats(inv, labels, stats, cent, 4, cv.CV_32S);
        const lab32 = labels.data32S;
        for (let i = 1; i < n; i++) {
          if (stats.intAt(i, cv.CC_STAT_AREA) < minArea * 0.5) continue;
          const m = M(); m.create(H, W, cv.CV_8U); const md = m.data;
          for (let p = 0; p < N; p++) md[p] = lab32[p] === i ? 255 : 0;
          cv.morphologyEx(m, m, cv.MORPH_CLOSE, k25);
          quadsFromMask(m, minArea, cands);
        }
        // C) lignes droites
        lineQuads(ge, W, H, minArea, cands);
        return cands;
      };
      const pick = cands => {
        let best = null, bs = 0;
        for (const q of cands) {
          const a = area(q); if (a < minArea) continue;
          const ss = sideScores(q, E, Ld, W, H);
          const iq = insideQuality(q, G4, C, W, H);
          const mn = Math.min(...ss), mean = ss.reduce((x, y) => x + y, 0) / 4;
          const score = (mn * 0.6 + mean * 0.4) * (0.3 + 0.7 * iq) * Math.sqrt(a / N) * (0.55 + 0.45 * aspectPrior(q));
          if (score > bs) { bs = score; best = q; }
        }
        return [best, bs];
      };
      // suivi : si le contour précédent tient toujours, inutile de tout rechercher
      if (prev) {
        const [pb, ps] = pick([prev]);
        if (pb && ps >= 0.3) { const r = orderQuad(refine(pb, E, W, H)); r.score = ps; r.tracked = true; return r; }
      }
      let [best, bs] = pick(generate(edges));
      if (bs < 0.25 && genEdges !== edges) {
        const [b2, s2] = pick(generate(genEdges));
        if (s2 > bs) { best = b2; bs = s2; }
      }
      if (!best || bs < 0.12) return null;
      const r = orderQuad(refine(best, E, W, H));
      r.score = bs;
      return r;
    } finally {
      for (const m of keep) { try { m.delete(); } catch (e) {} }
    }
  }

  return { init(c) { cv = c; }, detect, orderQuad };
})();
