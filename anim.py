"""
Moving picture of the furnace for the Streamlit pages: the burden layers come down and gas tracers go up.

Everything drawn comes from a stored (or freshly computed) steady-state 2D run:
  * layer pattern: the ore/coke cells of the layer-resolved fine grid (layers2d), turned into a "layer phase"
    that increases by one at every ore/coke boundary down each column; the picture moves this phase by a fixed
    number of layers per second (steady state: every column receives one charge per charging cycle);
  * ore colour: reduction degree f_s of the rings, glowing with the solid temperature of the rings;
  * cohesive zone: softened ore where the fine grid marks it; below the melting line only coke is left;
  * gas tracers: move along the computed mass flux, speed ~ G T / p (ideal-gas density), coloured by gas temperature.
The motion itself is added: burden sped up, gas slowed down. The model is steady state, not transient.
"""
import json

import numpy as np

T_TRANSIT = 3.6        # s for a median tracer to cross the furnace
LAYERS_PER_S = 0.55    # burden layers passing a point per second


def _fill_nan(F):
    G = F.copy()
    for j in range(G.shape[1]):
        m = np.isnan(G[:, j])
        if m.any() and (~m).any():
            G[m, j] = np.interp(np.flatnonzero(m), np.flatnonzero(~m), G[~m, j])
    for i in range(G.shape[0]):
        m = np.isnan(G[i])
        if m.any() and (~m).any():
            G[i, m] = np.interp(np.flatnonzero(m), np.flatnonzero(~m), G[i, ~m])
    return np.nan_to_num(G)


def layer_phase(coke, ins):
    """Layer phase on the fine grid: +1 at every ore/coke boundary going down a column; coke where floor is even.
    Columns that start below the stock line (stack wider than the throat) continue the phase of their inner
    neighbour, so the layers stay continuous across the radius."""
    nz, nr = coke.shape
    phi = np.full(coke.shape, np.nan)
    for j in range(nr):
        rows = np.flatnonzero(ins[:, j])
        if len(rows) == 0:
            continue
        i0, i1 = rows[0], rows[-1]
        col = coke[i0:i1 + 1, j].astype(int)
        b = np.flatnonzero(np.diff(col)) + 0.5
        loc = np.arange(len(col), dtype=float)
        if len(b) == 0:
            v = np.zeros(len(col)) + 0.5
        else:
            d0 = (b[1] - b[0]) if len(b) > 1 else 3.0
            d1 = (b[-1] - b[-2]) if len(b) > 1 else 3.0
            xs = np.concatenate([[b[0] - d0], b, [b[-1] + d1]])
            ys = np.arange(len(xs), dtype=float)
            v = np.interp(loc, xs, ys)
            v = np.where(loc < xs[0], (loc - xs[0]) / d0, v)
            v = np.where(loc > xs[-1], ys[-1] + (loc - xs[-1]) / d1, v)
        par0 = 0 if col[0] == 1 else 1
        if j == 0 or np.isnan(phi[i0, j - 1]):
            off = par0
        else:
            cands = np.arange(-80, 160)
            cands = cands[(cands % 2) == par0]
            off = cands[np.argmin(np.abs(v[0] + cands - phi[i0, j - 1]))]
        phi[i0:i1 + 1, j] = v + off
    return phi


def payload(d, f, burden=True, n_tracers=420):
    """Plain-number data for the JavaScript animation. d: 2D run summary (to_dict), f: fine field."""
    rc = np.asarray(f["rc"], float); zc = np.asarray(f["zc"], float)
    ins = np.asarray(f["inside"], bool); coke = np.asarray(f["coke"], bool); soft = np.asarray(f["soft"], bool)
    Gr = np.asarray(f["Gr"], float); Gz = np.asarray(f["Gz"], float)
    p = np.asarray(f["p"], float); Tg = np.asarray(f["Tg"], float)
    nz, nr = coke.shape
    zsoft = np.array([zc[np.flatnonzero(soft[:, j]).min()] if soft[:, j].any() else 99.0 for j in range(nr)])
    zmelt = np.array([zc[np.flatnonzero(soft[:, j]).max()] if soft[:, j].any() else 99.0 for j in range(nr)])
    pp = np.where(ins, np.maximum(p, 1.0), 1.0)
    VZ = np.where(ins, Gz / pp * Tg, 0.0)
    VR = np.where(ins, Gr / pp * Tg, 0.0)
    vref = float(np.median(VZ[ins & (VZ > 0)])) if np.any(ins & (VZ > 0)) else 1.0
    kv = float(np.max(d["z"])) / T_TRANSIT / max(vref, 1e-9)
    ib = int(np.searchsorted(zc, zc[-1] - 0.6))
    w = np.maximum(Gz[ib], 0) * rc * ins[ib]
    w = w / w.sum() if w.sum() > 0 else np.ones(nr) / nr
    xe = np.asarray(d["xe"], float)
    R = lambda a, n=3: np.round(np.asarray(a, float), n).ravel().tolist()
    out = dict(
        burden=bool(burden), nT=int(n_tracers), speed=LAYERS_PER_S,
        zg=R(d["z"]), Rg=R(d["R"]), H=float(np.max(d["z"])),
        rc=R(rc), zc=R(zc), nz=int(nz), nr=int(nr),
        ins=ins.astype(int).ravel().tolist(), soft=soft.astype(int).ravel().tolist(),
        phi=R(_fill_nan(layer_phase(coke, ins)), 2), zsoft=R(zsoft), zmelt=R(zmelt),
        VZ=R(VZ * kv, 3), VR=R(VR * kv, 3), Tg=R(Tg, 0), wsp=R(w, 4),
        xm=R(np.sqrt(0.5 * (xe[1:] ** 2 + xe[:-1] ** 2))), fs=R(np.clip(np.asarray(d["fs"], float), 0, 1)),
        t=R(d["t"], 0),
    )
    return out


JS = r"""
(function(){
const D = __DATA__, G = __GEOM__;
const cv = document.getElementById(G.id), ctx = cv.getContext('2d');
const W = cv.width, Hc = cv.height, k = G.k, Z0 = G.Z0, CX = W / 2;
const nz = D.nz, nr = D.nr, zc0 = D.zc[0], dzc = D.zc[1] - D.zc[0], rc0 = D.rc[0], drc = D.rc[1] - D.rc[0];
function interp(x, xs, ys){ if (x <= xs[0]) return ys[0]; const n = xs.length; if (x >= xs[n-1]) return ys[n-1];
  let lo = 0, hi = n - 1; while (hi - lo > 1){ const m = (lo + hi) >> 1; if (xs[m] > x) hi = m; else lo = m; }
  const a = (x - xs[lo]) / (xs[hi] - xs[lo]); return ys[lo] * (1 - a) + ys[hi] * a; }
function bil(F, z, r){ let fi = (z - zc0) / dzc, fj = (Math.abs(r) - rc0) / drc;
  fi = Math.min(Math.max(fi, 0), nz - 1.001); fj = Math.min(Math.max(fj, 0), nr - 1.001);
  const i = fi | 0, j = fj | 0, a = fi - i, b = fj - j;
  return F[i*nr+j]*(1-a)*(1-b) + F[(i+1)*nr+j]*a*(1-b) + F[i*nr+j+1]*(1-a)*b + F[(i+1)*nr+j+1]*a*b; }
function hex(h){ return [parseInt(h.substr(1,2),16)/255, parseInt(h.substr(3,2),16)/255, parseInt(h.substr(5,2),16)/255]; }
function cmap(stops){ const s = stops.map(hex), n = s.length - 1;
  return function(v){ v = Math.min(Math.max(v, 0), 1) * n; const i = Math.min(v | 0, n - 1), a = v - i;
    return [s[i][0]*(1-a)+s[i+1][0]*a, s[i][1]*(1-a)+s[i+1][1]*a, s[i][2]*(1-a)+s[i+1][2]*a]; }; }
const MOLTEN = cmap(["#1c1513","#3d1a12","#7a1f0e","#c2410c","#f08a24","#ffc75a","#fff3c4"]);
const RUST = cmap(["#5e2716","#7a3420","#94583a","#8f8780","#c4c9cc"]);
const GAS = cmap(["#4f6378","#7f9ab4","#b9cbd9","#fff3c4","#ffc75a","#fff8e6"]);
const COKE = hex("#2a2320"), SOFTD = hex("#5a2414");
// ring fields at every depth of the display
const H = D.H, zg = D.zg, Rg = D.Rg, nring = D.xm.length, nzr = zg.length;
const halfW = Math.ceil(Math.max(...Rg) * k) + 2, rows = Hc;
const N = halfW * rows;
const PH = new Float32Array(N), SW = new Float32Array(N), INS = new Uint8Array(N), BEL = new Uint8Array(N);
const OC = new Float32Array(N*3), CC = new Float32Array(N*3), SC = new Float32Array(N*3);
for (let iy = 0; iy < rows; iy++){
  const z = Z0 + (iy + 0.5) / k; if (z < 0 || z > H) continue;
  const Rz = interp(z, zg, Rg);
  const fsz = [], tz = [];
  for (let q = 0; q < nring; q++){ fsz.push(interp(z, zg, D.fs.slice(q*nzr, (q+1)*nzr))); tz.push(interp(z, zg, D.t.slice(q*nzr, (q+1)*nzr))); }
  for (let ix = 0; ix < halfW; ix++){
    const r = (ix + 0.5) / k; if (r > Rz) continue;
    const n = iy * halfW + ix; INS[n] = 1;
    PH[n] = bil(D.phi, z, r); SW[n] = Math.min(bil(D.soft, z, r) * 2.5, 1);
    BEL[n] = z > interp(r, D.rc, D.zmelt) ? 1 : 0;
    const x = Math.min(r / Rz, 1), fs = interp(x, D.xm, fsz), ts = interp(x, D.xm, tz);
    const glow = Math.pow(Math.min(Math.max((ts - 420) / 1100, 0), 1), 1.4);
    const ru = RUST(fs), mo = MOLTEN(Math.min(Math.max((ts - 150) / 1750, 0), 1)), mc = MOLTEN(Math.min(Math.max((ts - 350) / 2200, 0), 1));
    const sm = MOLTEN(Math.min(Math.max((ts - 250) / 1600, 0), 1));
    for (let c = 0; c < 3; c++){
      OC[n*3+c] = ru[c] * (1 - 0.75*glow) + mo[c] * glow;
      CC[n*3+c] = COKE[c] * (1 - 0.8*glow) + mc[c] * 0.8 * glow;
      SC[n*3+c] = sm[c] * 0.9 + SOFTD[c] * 0.1;
    }
  }
}
// grain that moves with the burden
const NOI = new Float32Array(256*256);
{ let s = 7; const rnd = () => (s = (s * 16807) % 2147483647) / 2147483647; const raw = new Float32Array(256*256);
  for (let i = 0; i < raw.length; i++) raw[i] = rnd();
  for (let y = 0; y < 256; y++) for (let x = 0; x < 256; x++){ let a = 0;
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) a += raw[((y+dy)&255)*256 + ((x+dx)&255)];
    NOI[y*256+x] = a / 9 - 0.5; } }
// gas tracers
const NT = D.nT, NH = 6, wsp = D.wsp, cum = []; { let a = 0; for (const v of wsp){ a += v; cum.push(a); } }
const pz = new Float32Array(NT), pr = new Float32Array(NT), age = new Float32Array(NT), hz = new Float32Array(NT*NH), hr = new Float32Array(NT*NH);
let seed = 11; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
function spawn(p, fill){ const u = rnd() * cum[cum.length-1]; let j = 0; while (j < cum.length - 1 && cum[j] < u) j++;
  pr[p] = (D.rc[j] + (rnd() - 0.5) * drc) * (rnd() < 0.5 ? -1 : 1);
  pz[p] = fill ? H - 0.05 - rnd() * (H - 0.2) : H - 0.05 - rnd() * 0.5; age[p] = fill ? 1 : 0;
  for (let h = 0; h < NH; h++){ hz[p*NH+h] = pz[p]; hr[p*NH+h] = pr[p]; } }
for (let p = 0; p < NT; p++) spawn(p, true);
function stepT(dt){
  for (let p = 0; p < NT; p++){
    for (let h = NH - 1; h > 0; h--){ hz[p*NH+h] = hz[p*NH+h-1]; hr[p*NH+h] = hr[p*NH+h-1]; }
    let z = pz[p], r = pr[p];
    for (let s = 0; s < 3; s++){ const hh = dt / 3, sg = r < 0 ? -1 : 1;
      let vz = bil(D.VZ, z, r), vr = bil(D.VR, z, r) * sg;
      const z2 = z - vz * hh * 0.5, r2 = r + vr * hh * 0.5;
      vz = bil(D.VZ, z2, r2); vr = bil(D.VR, z2, r2) * (r2 < 0 ? -1 : 1);
      z -= vz * hh; r += vr * hh;
      const Rl = interp(Math.min(Math.max(z, 0), H), zg, Rg) - 0.06; r = Math.min(Math.max(r, -Rl), Rl); }
    pz[p] = z; pr[p] = r; age[p] += dt; hz[p*NH] = z; hr[p*NH] = r;
    if (z < 0.05 || z > H + 0.1) spawn(p, false);
  }
}
const img = ctx.createImageData(W, Hc);
let t0 = null, tp = 0, paused = !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
const btn = document.getElementById(G.id + "_b");
function label(){ if (btn) btn.textContent = paused ? G.play : G.pause; }
if (btn) btn.onclick = () => { paused = !paused; label(); if (!paused){ t0 = null; requestAnimationFrame(frame); } };
label();
function shell(){
  ctx.strokeStyle = "#8c98a4"; ctx.lineWidth = Math.max(2, 0.12 * k * 2); ctx.lineJoin = "round"; ctx.lineCap = "round";
  for (const s of [-1, 1]){ ctx.beginPath();
    for (let i = 0; i < zg.length; i++){ const x = CX + s * (Rg[i] + 0.12) * k, y = (zg[i] - Z0) * k; if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y); }
    ctx.stroke(); }
  ctx.beginPath(); ctx.moveTo(CX - (Rg[0] + 0.12) * k, -Z0 * k); ctx.lineTo(CX + (Rg[0] + 0.12) * k, -Z0 * k); ctx.lineWidth = 1.5; ctx.stroke();
}
function draw(t){
  if (D.burden){
    const px = img.data, sp = D.speed * t, e = 0.12;
    for (let iy = 0; iy < rows; iy++) for (let ix = 0; ix < halfW; ix++){
      const n = iy * halfW + ix; if (!INS[n]) continue;
      const ph = PH[n] - sp; let u = ph % 2; if (u < 0) u += 2;
      let ow = Math.min(Math.max((u - 1) / e + 0.5, 0), 1) * Math.min(Math.max((2 - u) / e + 0.5, 0), 1);
      if (BEL[n]) ow = 0;
      const nv = 1 + 0.14 * NOI[((Math.floor(ph * 26) & 255) << 8) + (ix & 255)], sw = SW[n];
      for (const xx of [CX + ix, CX - 1 - ix]){
        const o = (iy * W + Math.floor(xx)) * 4;
        for (let c = 0; c < 3; c++){
          const oc = OC[n*3+c] * (1 - sw) + SC[n*3+c] * sw;
          px[o+c] = Math.min(255, 255 * nv * (CC[n*3+c] * (1 - ow) + oc * ow)); }
        px[o+3] = 255; }
    }
    ctx.putImageData(img, 0, 0);
  } else ctx.clearRect(0, 0, W, Hc);
  ctx.globalCompositeOperation = "lighter"; ctx.lineWidth = 1.4;
  for (let p = 0; p < NT; p++){
    const fade = Math.min(age[p] / 0.4, 1), Tk = bil(D.Tg, pz[p], pr[p]), c = GAS((Tk - 500) / 1600);
    for (let h = 0; h < NH - 1; h++){
      const a = (1 - h / (NH - 1)) * (D.burden ? 0.55 : 0.8) * fade;
      ctx.strokeStyle = `rgba(${c[0]*255|0},${c[1]*255|0},${c[2]*255|0},${a})`;
      ctx.beginPath(); ctx.moveTo(CX + hr[p*NH+h] * k, (hz[p*NH+h] - Z0) * k); ctx.lineTo(CX + hr[p*NH+h+1] * k, (hz[p*NH+h+1] - Z0) * k); ctx.stroke(); }
  }
  ctx.globalCompositeOperation = "source-over";
  if (D.burden) shell();
}
function frame(ts){
  if (paused) return;
  if (t0 === null) t0 = ts - tp * 1000;
  const t = (ts - t0) / 1000, dt = Math.min(t - tp, 0.05); tp = t;
  stepT(dt); draw(t);
  requestAnimationFrame(frame);
}
for (let i = 0; i < 40; i++) stepT(1/30);
draw(0);
if (!paused) requestAnimationFrame(frame);
})();
"""


def canvas_html(cid, P, data, pause="Pause", play="Play", glow=True):
    """<canvas> placed like Place.img, plus its script. P: castui.Place of the stage."""
    geom = dict(id=cid, k=P.k, Z0=P.g.Z0, pause=pause, play=play)
    f = "filter:drop-shadow(0 0 55px rgba(240,138,36,.30));" if glow else ""
    w = int(round(P.w)); h = int(round(P.h))
    return (f'<canvas id="{cid}" width="{w}" height="{h}" style="position:absolute;left:{P.l:.0f}px;top:{P.t:.0f}px;'
            f'width:{w}px;height:{h}px;{f}"></canvas>',
            "<script>" + JS.replace("__DATA__", json.dumps(data, separators=(",", ":")))
            .replace("__GEOM__", json.dumps(geom)) + "</script>")


def page(css, stage_html, scripts):
    """A small HTML document for st.components.v1.html: the page style, the stage and the scripts."""
    return ("<!doctype html><html><head><meta charset='utf-8'>" + css
            + "<style>html,body{margin:0;background:transparent!important;overflow:hidden;color:#efe6dc;font-family:Plex,sans-serif}"
              ".abtn{position:absolute;font:600 12.5px Plex,sans-serif;color:#efe6dc;background:#231d1b;border:1px solid #4a3f39;"
              "border-radius:4px;padding:5px 12px;cursor:pointer}.abtn:hover{border-color:#ffc75a;color:#ffc75a}"
              ".abtn:focus-visible{outline:2px solid #ffc75a;outline-offset:2px}</style></head><body>"
            + stage_html + scripts + "</body></html>")
