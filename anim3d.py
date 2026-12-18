"""
Moving 3D picture of the furnace for the Overview page (three.js, bundled in assets/js, so it works offline).

It shows the stored 2D (axisymmetric) result turned around the furnace axis, with a quarter cut away:
  * the two cut faces carry the moving burden of anim.py (ore/coke layers coming down, ore coloured by reduction
    and glowing with the solid temperature, softened ore in the cohesive zone);
  * gas tracers rise along the computed gas flow on the cut faces, coloured by gas temperature or by CO utilisation;
  * the wall is a faint shell, the top of the cohesive zone a translucent shell inside it.
Nothing here adds physics: the model is 2D and steady; the motion and the third dimension are for display.
"""
import json
import os

import numpy as np

import anim as AN

_JS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "js")
_LIB = None


def _lib():
    global _LIB
    if _LIB is None:
        _LIB = "".join(open(os.path.join(_JS_DIR, n), encoding="utf-8").read() + "\n"
                       for n in ("three.min.js", "OrbitControls.js"))
    return _LIB


def payload(d, f, n_tracers=360):
    P = AN.payload(d, f, True, n_tracers)
    P["co"] = np.round(np.clip(np.asarray(d["co"], float), 0, 1), 3).ravel().tolist()
    return P


JS = r"""
(function(){
const D = __DATA__, O = __OPT__;
const wrap = document.getElementById('w3');
function interp(x, xs, ys){ if (x <= xs[0]) return ys[0]; const n = xs.length; if (x >= xs[n-1]) return ys[n-1];
  let lo = 0, hi = n - 1; while (hi - lo > 1){ const m = (lo + hi) >> 1; if (xs[m] > x) hi = m; else lo = m; }
  const a = (x - xs[lo]) / (xs[hi] - xs[lo]); return ys[lo] * (1 - a) + ys[hi] * a; }
const nz = D.nz, nr = D.nr, zc0 = D.zc[0], dzc = D.zc[1] - D.zc[0], rc0 = D.rc[0], drc = D.rc[1] - D.rc[0];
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
const COUSE = cmap(["#fff3c4","#ffc75a","#f08a24","#b9cbd9","#7f9ab4","#4f6378"]);
const COKE = hex("#2a2320"), SOFTD = hex("#5a2414");
const H = D.H, zg = D.zg, Rg = D.Rg, nring = D.xm.length, nzr = zg.length, Rmax = Math.max(...Rg);
// ---------- burden texture (half section r >= 0, row 0 = stock line)
const k = O.k, TW = Math.ceil(Rmax * k) + 2, TH = Math.ceil(H * k) + 2, N = TW * TH;
const PH = new Float32Array(N), SW = new Float32Array(N), INS = new Uint8Array(N), BEL = new Uint8Array(N);
const OC = new Float32Array(N*3), CC = new Float32Array(N*3), SC = new Float32Array(N*3), BC = new Uint8Array(N*3);
const BANDS = O.bands.map(b => [b[0], b[1], hex(b[2])]);
function bandCol(tc){ for (const b of BANDS) if (tc >= b[0] && tc < b[1]) return b[2]; return BANDS[BANDS.length-1][2]; }
for (let iy = 0; iy < TH; iy++){
  const z = (iy + 0.5) / k; if (z > H) continue;
  const Rz = interp(z, zg, Rg), fsz = [], tz = [];
  for (let q = 0; q < nring; q++){ fsz.push(interp(z, zg, D.fs.slice(q*nzr, (q+1)*nzr))); tz.push(interp(z, zg, D.t.slice(q*nzr, (q+1)*nzr))); }
  for (let ix = 0; ix < TW; ix++){
    const r = (ix + 0.5) / k; if (r > Rz) continue;
    const n = iy * TW + ix; INS[n] = 1;
    PH[n] = bil(D.phi, z, r); SW[n] = Math.min(bil(D.soft, z, r) * 2.5, 1);
    { const bcol = bandCol(bil(D.Tg, z, r) - 273.15); BC[n*3] = bcol[0]*255; BC[n*3+1] = bcol[1]*255; BC[n*3+2] = bcol[2]*255; }
    BEL[n] = z > interp(r, D.rc, D.zmelt) ? 1 : 0;
    const x = Math.min(r / Rz, 1), fs = interp(x, D.xm, fsz), ts = interp(x, D.xm, tz);
    const glow = Math.pow(Math.min(Math.max((ts - 420) / 1100, 0), 1), 1.4);
    const ru = RUST(fs), mo = MOLTEN(Math.min(Math.max((ts - 150) / 1750, 0), 1)), mc = MOLTEN(Math.min(Math.max((ts - 350) / 2200, 0), 1));
    const sm = MOLTEN(Math.min(Math.max((ts - 250) / 1600, 0), 1));
    for (let c = 0; c < 3; c++){
      OC[n*3+c] = ru[c] * (1 - 0.75*glow) + mo[c] * glow;
      CC[n*3+c] = COKE[c] * (1 - 0.8*glow) + mc[c] * 0.8 * glow;
      SC[n*3+c] = sm[c] * 0.9 + SOFTD[c] * 0.1; }
  }
}
const NOI = new Float32Array(256*256);
{ let s = 7; const rnd = () => (s = (s * 16807) % 2147483647) / 2147483647; const raw = new Float32Array(256*256);
  for (let i = 0; i < raw.length; i++) raw[i] = rnd();
  for (let y = 0; y < 256; y++) for (let x = 0; x < 256; x++){ let a = 0;
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) a += raw[((y+dy)&255)*256 + ((x+dx)&255)];
    NOI[y*256+x] = a / 9 - 0.5; } }
const cv = document.createElement('canvas'); cv.width = TW; cv.height = TH;
const cx = cv.getContext('2d'), img = cx.createImageData(TW, TH);
let look = O.look || 'bands', drawn = false;
function burden(t){
  const px = img.data, sp = D.speed * t, e = 0.12;
  if (look === 'bands'){
    if (drawn) return;
    for (let n = 0; n < N; n++){ const o = n * 4; if (!INS[n]){ px[o+3] = 0; continue; }
      px[o] = BC[n*3]; px[o+1] = BC[n*3+1]; px[o+2] = BC[n*3+2]; px[o+3] = 255; }
    cx.putImageData(img, 0, 0); drawn = true; tex.needsUpdate = true; return;
  }
  for (let n = 0; n < N; n++){
    const o = n * 4; if (!INS[n]){ px[o+3] = 0; continue; }
    const ix = n % TW, ph = PH[n] - sp; let u = ph % 2; if (u < 0) u += 2;
    let ow = Math.min(Math.max((u - 1) / e + 0.5, 0), 1) * Math.min(Math.max((2 - u) / e + 0.5, 0), 1);
    if (BEL[n]) ow = 0;
    const nv = 1 + 0.14 * NOI[((Math.floor(ph * 26) & 255) << 8) + (ix & 255)], sw = SW[n];
    for (let c = 0; c < 3; c++){
      const oc = OC[n*3+c] * (1 - sw) + SC[n*3+c] * sw;
      px[o+c] = Math.min(255, 255 * nv * (CC[n*3+c] * (1 - ow) + oc * ow)); }
    px[o+3] = 255;
  }
  cx.putImageData(img, 0, 0);
}
// ---------- scene
const renderer = new THREE.WebGLRenderer({antialias: true, alpha: true});
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
wrap.appendChild(renderer.domElement);
const scene = new THREE.Scene();
const cam = new THREE.PerspectiveCamera(28, 1, 0.1, 600);
const ctl = new THREE.OrbitControls(cam, renderer.domElement);
ctl.target.set(0, -H * 0.52, 0); ctl.enableDamping = true; ctl.dampingFactor = 0.08; ctl.enablePan = false;
ctl.minDistance = H * 0.6; ctl.maxDistance = H * 4; ctl.rotateSpeed = 0.7;
{ const dir = new THREE.Vector3(1.0, 0.30, 0.62).normalize(); cam.position.copy(ctl.target).addScaledVector(dir, H * 2.45); }
scene.add(new THREE.AmbientLight(0xffffff, 0.75));
const sun = new THREE.DirectionalLight(0xffffff, 0.7); sun.position.set(20, 30, 25); scene.add(sun);
const tex = new THREE.CanvasTexture(cv); tex.magFilter = THREE.LinearFilter; tex.minFilter = THREE.LinearFilter;
if ('colorSpace' in tex) tex.colorSpace = THREE.SRGBColorSpace; else tex.encoding = THREE.sRGBEncoding;
renderer.outputEncoding = THREE.sRGBEncoding;
const W2 = TW / k, H2 = TH / k;
function face(dx, dz){
  const g = new THREE.BufferGeometry();
  const P = [0,0,0, W2*dx,0,W2*dz, 0,-H2,0, W2*dx,-H2,W2*dz], U = [0,1, 1,1, 0,0, 1,0];
  g.setAttribute('position', new THREE.Float32BufferAttribute(P, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(U, 2));
  g.setIndex([0,2,1, 1,2,3]);
  return new THREE.Mesh(g, new THREE.MeshBasicMaterial({map: tex, transparent: true, alphaTest: 0.5, side: THREE.DoubleSide}));
}
scene.add(face(1, 0)); scene.add(face(0, 1));
const PHI0 = Math.PI / 2, PHIL = Math.PI * 1.5;
const prof = zg.map((z, i) => new THREE.Vector2(Rg[i] + 0.12, -z));
const wall = new THREE.Mesh(new THREE.LatheGeometry(prof, 96, PHI0, PHIL),
  new THREE.MeshStandardMaterial({color: 0x8c98a4, metalness: 0.35, roughness: 0.55, transparent: true, opacity: 0.17, side: THREE.DoubleSide, depthWrite: false}));
scene.add(wall);
const lineM = new THREE.LineBasicMaterial({color: 0xa9b3bd});
function line(pts){ scene.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), lineM)); }
for (const [dx, dz] of [[1, 0], [0, 1]]) line(zg.map((z, i) => new THREE.Vector3((Rg[i] + 0.12) * dx, -z, (Rg[i] + 0.12) * dz)));
let ib = 0; for (let i = 1; i < Rg.length; i++) if (Rg[i] > Rg[ib]) ib = i;
for (const i of [0, ib, zg.length - 1]){ const pts = [];
  for (let s = 0; s <= 72; s++){ const ph = PHI0 + PHIL * s / 72, r = Rg[i] + 0.12; pts.push(new THREE.Vector3(r * Math.sin(ph), -zg[i], r * Math.cos(ph))); }
  line(pts); }
line([new THREE.Vector3(0, 0.8, 0), new THREE.Vector3(0, -H - 0.8, 0)]);
{ const pts = [];
  for (let j = 0; j < D.rc.length; j++){ const r = D.rc[j], zs = D.zsoft[j]; if (zs > 90 || r > interp(zs, zg, Rg)) continue; pts.push(new THREE.Vector2(r, -zs)); }
  if (pts.length > 3){
    pts.unshift(new THREE.Vector2(0, pts[0].y));
    const czm = new THREE.Mesh(new THREE.LatheGeometry(pts, 96, PHI0, PHIL),
      new THREE.MeshBasicMaterial({color: 0xf08a24, transparent: true, opacity: 0.30, side: THREE.DoubleSide, depthWrite: false}));
    scene.add(czm); } }
// ---------- gas tracers on the two cut faces
const NT = D.nT, NH = 6, wsp = D.wsp, cum = []; { let a = 0; for (const v of wsp){ a += v; cum.push(a); } }
const pz = new Float32Array(NT), pr = new Float32Array(NT), age = new Float32Array(NT), side = new Uint8Array(NT);
const hz = new Float32Array(NT*NH), hr = new Float32Array(NT*NH);
let seed = 11; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
function spawn(p, fill){ const u = rnd() * cum[cum.length-1]; let j = 0; while (j < cum.length - 1 && cum[j] < u) j++;
  pr[p] = Math.abs(D.rc[j] + (rnd() - 0.5) * drc); side[p] = rnd() < 0.5 ? 0 : 1;
  pz[p] = fill ? H - 0.05 - rnd() * (H - 0.2) : H - 0.05 - rnd() * 0.5; age[p] = fill ? 1 : 0;
  for (let h = 0; h < NH; h++){ hz[p*NH+h] = pz[p]; hr[p*NH+h] = pr[p]; } }
for (let p = 0; p < NT; p++) spawn(p, true);
function stepT(dt){
  for (let p = 0; p < NT; p++){
    for (let h = NH - 1; h > 0; h--){ hz[p*NH+h] = hz[p*NH+h-1]; hr[p*NH+h] = hr[p*NH+h-1]; }
    let z = pz[p], r = pr[p];
    for (let s = 0; s < 3; s++){ const hh = dt / 3;
      let vz = bil(D.VZ, z, r), vr = bil(D.VR, z, r);
      const z2 = z - vz * hh * 0.5, r2 = r + vr * hh * 0.5;
      vz = bil(D.VZ, z2, r2); vr = bil(D.VR, z2, r2);
      z -= vz * hh; r += vr * hh;
      const Rl = interp(Math.min(Math.max(z, 0), H), zg, Rg) - 0.06; r = Math.min(Math.max(r, 0.02), Rl); }
    pz[p] = z; pr[p] = r; age[p] += dt; hz[p*NH] = z; hr[p*NH] = r;
    if (z < 0.05 || z > H + 0.1) spawn(p, false);
  }
}
const OFF = 0.07;
const segPos = new Float32Array(NT * (NH-1) * 6), segCol = new Float32Array(NT * (NH-1) * 6);
const segG = new THREE.BufferGeometry();
segG.setAttribute('position', new THREE.BufferAttribute(segPos, 3)); segG.setAttribute('color', new THREE.BufferAttribute(segCol, 3));
scene.add(new THREE.LineSegments(segG, new THREE.LineBasicMaterial({vertexColors: true, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false})));
const hPos = new Float32Array(NT * 3), hCol = new Float32Array(NT * 3), hG = new THREE.BufferGeometry();
hG.setAttribute('position', new THREE.BufferAttribute(hPos, 3)); hG.setAttribute('color', new THREE.BufferAttribute(hCol, 3));
scene.add(new THREE.Points(hG, new THREE.PointsMaterial({size: 0.16, vertexColors: true, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false})));
let mode = 'co';
function gasColour(z, r){
  if (mode === 'T') return GAS((bil(D.Tg, z, r) - 500) / 1600);
  const Rz = interp(Math.min(Math.max(z, 0), H), zg, Rg), x = Math.min(r / Rz, 1), v = [];
  for (let q = 0; q < nring; q++) v.push(interp(z, zg, D.co.slice(q*nzr, (q+1)*nzr)));
  return COUSE(interp(x, D.xm, v) / 0.62);
}
function put(arr, o, side, r, z){ arr[o] = side ? OFF : r; arr[o+1] = -z; arr[o+2] = side ? r : OFF; }
function tracers(){
  let s = 0;
  for (let p = 0; p < NT; p++){
    const fade = Math.min(age[p] / 0.4, 1), c = gasColour(pz[p], pr[p]);
    for (let h = 0; h < NH - 1; h++){
      const a1 = (1 - h / (NH - 1)) * 0.5 * fade, a2 = (1 - (h + 1) / (NH - 1)) * 0.5 * fade, o = s * 6;
      put(segPos, o, side[p], hr[p*NH+h], hz[p*NH+h]); put(segPos, o + 3, side[p], hr[p*NH+h+1], hz[p*NH+h+1]);
      for (let q = 0; q < 3; q++){ segCol[o+q] = c[q] * a1; segCol[o+3+q] = c[q] * a2; }
      s++; }
    put(hPos, p * 3, side[p], pr[p], pz[p]);
    for (let q = 0; q < 3; q++) hCol[p*3+q] = c[q] * 0.75 * fade;
  }
  segG.attributes.position.needsUpdate = true; segG.attributes.color.needsUpdate = true;
  hG.attributes.position.needsUpdate = true; hG.attributes.color.needsUpdate = true;
}
// ---------- controls in the frame
let paused = !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
const bp = document.getElementById('b3p'), bt = document.getElementById('b3t'), bc = document.getElementById('b3c');
const key = document.getElementById('k3'), kl = document.getElementById('k3l'), kr = document.getElementById('k3r'), kn = document.getElementById('k3n');
function grad(f){ const st = []; for (let i = 0; i <= 8; i++){ const c = f(i / 8); st.push(`rgb(${c[0]*255|0},${c[1]*255|0},${c[2]*255|0}) ${i*12.5}%`); } return `linear-gradient(90deg,${st.join(',')})`; }
function legend(){
  bt.classList.toggle('on', mode === 'T'); bc.classList.toggle('on', mode === 'co');
  if (mode === 'T'){ key.style.background = grad(GAS); kl.textContent = '500 K'; kr.textContent = '2100 K'; kn.textContent = O.lT; }
  else { key.style.background = grad(COUSE); kl.textContent = '0'; kr.textContent = '0.62'; kn.textContent = O.lC; }
}
bp.onclick = () => { paused = !paused; bp.textContent = paused ? O.play : O.pause; };
bp.textContent = paused ? O.play : O.pause;
bt.onclick = () => { mode = 'T'; legend(); tracers(); };
const bb = document.getElementById('b3b'), bl = document.getElementById('b3l'), bk = document.getElementById('k3b');
function lookUI(){ bb.classList.toggle('on', look === 'bands'); bl.classList.toggle('on', look === 'layers'); bk.style.display = look === 'bands' ? 'block' : 'none'; }
bb.onclick = () => { look = 'bands'; drawn = false; burden(t); tex.needsUpdate = true; lookUI(); };
bl.onclick = () => { look = 'layers'; burden(t); tex.needsUpdate = true; lookUI(); };
lookUI();
bc.onclick = () => { mode = 'co'; legend(); tracers(); };
legend();
function size(){ const w = wrap.clientWidth, h = wrap.clientHeight; renderer.setSize(w, h); cam.aspect = w / h; cam.updateProjectionMatrix(); }
window.addEventListener('resize', size); size();
for (let i = 0; i < 40; i++) stepT(1/30);
let t = 0, last = null;
burden(0); tex.needsUpdate = true; tracers();
function frame(ts){
  const dt = last === null ? 0 : Math.min((ts - last) / 1000, 0.05); last = ts;
  if (!paused && dt > 0){ t += dt; stepT(dt); if (look !== 'bands'){ burden(t); tex.needsUpdate = true; } tracers(); }
  ctl.update(); renderer.render(scene, cam);
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
})();
"""


def html(data, css, labels, height=880):
    """Whole HTML document for st.iframe: the 3D stage, its buttons and legend, three.js inline."""
    from castui import BANDS, band_name
    opt = dict(k=36, look=labels.get("look", "bands"),
               bands=[[max(lo, -1e6), min(hi, 1e6), c] for lo, hi, c in BANDS],
               pause=labels.get("pause", "Pause"), play=labels.get("play", "Play"),
               lT=labels.get("lT", "Gas temperature"), lC=labels.get("lC", "CO turned into CO2"))
    ui = (f'<div id="w3" style="position:absolute;inset:0"></div>'
          '<div style="position:absolute;left:14px;top:12px;display:flex;gap:8px;flex-wrap:wrap;align-items:center">'
          f'<button id="b3p" class="abtn" style="position:static">{opt["pause"]}</button>'
          f'<span class=g3>{labels.get("colour", "Gas colour")}</span>'
          f'<button id="b3c" class="abtn tg" style="position:static">{labels.get("co", "CO used")}</button>'
          f'<button id="b3t" class="abtn tg" style="position:static">{labels.get("T", "Temperature")}</button>'
          f'<span class=g3 style="margin-left:10px">{labels.get("inside", "Inside")}</span>'
          f'<button id="b3b" class="abtn tg" style="position:static">{labels.get("bands", "Colour bands")}</button>'
          f'<button id="b3l" class="abtn tg" style="position:static">{labels.get("layers", "Layers")}</button></div>'
          '<div id="k3b" class=g3 style="position:absolute;left:14px;bottom:66px;width:250px;line-height:1.7;z-index:2;pointer-events:none">'
          + labels.get("bandsT", "Gas temperature bands") + '<br>'
          + "".join(f'<span style="white-space:nowrap;margin-right:8px"><i style="display:inline-block;width:12px;height:9px;'
                    f'background:{c};margin-right:4px"></i>{band_name(lo, hi)}</span>' for lo, hi, c in BANDS) + '</div>'
          '<div style="position:absolute;left:14px;bottom:14px;width:250px">'
          '<div id="k3n" class=g3 style="margin-bottom:5px"></div><div id="k3" style="height:9px;border-radius:2px"></div>'
          '<div class=g3 style="display:flex;justify-content:space-between;margin-top:3px"><span id="k3l"></span><span id="k3r"></span></div></div>'
          f'<div class=g3 style="position:absolute;right:14px;bottom:14px;text-align:right;max-width:330px">{labels.get("hint", "")}</div>')
    style = ("<style>.g3{font:500 12px Plex,sans-serif;color:#cbbdb0}.tg.on{border-color:#ffc75a;color:#ffc75a}"
             "canvas{display:block;outline:none}</style>")
    return ("<!doctype html><html><head><meta charset='utf-8'>" + css + style
            + "<style>html,body{margin:0;height:100%;background:transparent!important;overflow:hidden;color:#efe6dc;font-family:Plex,sans-serif}"
              ".abtn{font:600 12.5px Plex,sans-serif;color:#efe6dc;background:#231d1b;border:1px solid #4a3f39;"
              "border-radius:4px;padding:5px 12px;cursor:pointer}.abtn:hover{border-color:#ffc75a;color:#ffc75a}"
              ".abtn:focus-visible{outline:2px solid #ffc75a;outline-offset:2px}</style></head>"
            + f"<body><div style='position:relative;height:{height}px'>" + ui + "</div>"
            + "<script>" + _lib() + "</script><script>"
            + JS.replace("__DATA__", json.dumps(data, separators=(",", ":"))).replace("__OPT__", json.dumps(opt))
            + "</script></body></html>")
