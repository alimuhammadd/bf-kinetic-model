"""Animated shrinking-core view for the 1D page: one ore particle followed from the stock line to the tuyeres.

Unreacted-core model (Muchi 1967, R1): the unreduced core has radius (1 - f_s)^(1/3) of the particle.
All numbers come from the 1D run passed in; nothing here is a model of its own.
"""
import json
import numpy as np


def data(r, n=61):
    z = np.asarray(r["z"], float)
    zz = np.linspace(z[0], z[-1], n)
    zg = np.asarray(r["zg"], float); Rg = np.asarray(r["Dg"], float) / 2
    return dict(
        z=np.round(zz, 2).tolist(),
        fs=np.round(np.clip(np.interp(zz, z, r["fs"]), 0, 1), 3).tolist(),
        t=np.round(np.interp(zz, z, np.asarray(r["t"], float) - 273.15), 0).tolist(),
        x=np.round(np.interp(zz, z, r["x"]), 3).tolist(),
        zg=np.round(zg, 2).tolist(), Rg=np.round(Rg, 2).tolist(), H=float(z[-1]))


JS = r"""
(function(){
const D = __DATA__, L = __LAB__;
const $ = id => document.getElementById(id);
const n = D.z.length; let i = 0, playing = !(window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches), acc = 0, last = null;
// mini furnace outline
const W = 170, HP = 430, top = 22, sc = (HP - 40) / D.H, Rm = Math.max(...D.Rg), sx = 62 / Rm;
let L1 = [], R1 = [];
for (let k = 0; k < D.zg.length; k++){ const y = top + D.zg[k] * sc; L1.push(`${(85 - D.Rg[k]*sx).toFixed(1)},${y.toFixed(1)}`); R1.unshift(`${(85 + D.Rg[k]*sx).toFixed(1)},${y.toFixed(1)}`); }
$('fur').setAttribute('points', L1.concat(R1).join(' '));
$('st').textContent = L.stock; $('tu').textContent = L.tuy; $('tu').setAttribute('y', top + D.H * sc + 18);
$('sl').max = n - 1;
function stage(f, t){
  if (t >= 1400) return [L.s4, L.d4];
  if (f < 0.111) return [L.s1, L.d1];
  if (f < 0.333) return [L.s2, t < 700 ? L.d2a : L.d2b];
  return [L.s3, t >= 1200 ? L.d3b : L.d3a];
}
function draw(){
  const z = D.z[i], f = D.fs[i], t = D.t[i], x = D.x[i], melt = t >= 1400, ratio = Math.cbrt(1 - f);
  const y = top + z * sc; $('dot').setAttribute('cy', y); $('dl').setAttribute('y1', y); $('dl').setAttribute('y2', y);
  $('core').setAttribute('r', (110 * ratio).toFixed(1));
  $('part').style.opacity = melt ? 0 : 1; $('drop').style.opacity = melt ? 1 : 0;
  $('rim').setAttribute('stroke-dasharray', t >= 1200 && !melt ? '7 6' : 'none');
  $('pc').textContent = melt ? '' : Math.round(ratio * 100) + ' % ' + L.core;
  $('vz').textContent = z.toFixed(1) + ' m'; $('vt').textContent = t + ' °C'; $('vf').textContent = f.toFixed(2); $('vx').textContent = x.toFixed(3);
  const s = stage(f, t); $('sg').textContent = s[0]; $('sd').textContent = s[1];
  $('sl').value = i; $('pp').textContent = playing ? L.pause : L.play;
}
function frame(ts){
  const dt = last === null ? 0 : (ts - last) / 1000; last = ts;
  if (playing){ acc += dt; const step = i === n - 1 ? 1.8 : 0.22; if (acc > step){ acc = 0; i = (i + 1) % n; draw(); } }
  requestAnimationFrame(frame);
}
$('pp').onclick = () => { playing = !playing; draw(); };
$('sl').oninput = e => { i = +e.target.value; playing = false; draw(); };
draw(); requestAnimationFrame(frame);
})();
"""


def html(r, css, L, height=560):
    d = data(r)
    arrows = ""
    for k in range(8):
        a = k * np.pi / 4 + 0.3
        x1, y1 = 180 + 160 * np.cos(a), 180 + 160 * np.sin(a)
        x2, y2 = 180 + 124 * np.cos(a), 180 + 124 * np.sin(a)
        arrows += (f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#ffc75a" stroke-width="3" '
                   f'marker-end="url(#pa)"></line>')
    card = lambda lab, id_: (f'<div class=cd><div class=cl>{lab}</div><div class=cv id="{id_}"></div></div>')
    body = f"""
<div class=wrap>
 <svg width="170" height="{height - 20}" viewBox="0 0 170 470" role="img" aria-label="{L['mini']}">
  <polygon id="fur" fill="#2a211d" stroke="#8c98a4" stroke-width="4" stroke-linejoin="round"></polygon>
  <line id="dl" x1="20" x2="150" stroke="#ffc75a" stroke-width="1.4" stroke-dasharray="4 4"></line>
  <circle id="dot" cx="85" r="8" fill="#ffc75a"></circle>
  <text id="st" x="85" y="12" text-anchor="middle" class=sm></text><text id="tu" x="85" text-anchor="middle" class=sm></text>
 </svg>
 <svg width="360" height="360" viewBox="0 0 360 360" role="img" aria-label="{L['big']}">
  <defs><marker id="pa" viewBox="0 0 10 10" refX="5" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#ffc75a"></path></marker></defs>
  <g id="part"><g class=co>{arrows}</g>
   <circle cx="180" cy="180" r="110" fill="#8c98a4"></circle><circle id="core" cx="180" cy="180" r="110" fill="#b5532a"></circle>
   <circle id="rim" cx="180" cy="180" r="110" fill="none" stroke="#efe6dc" stroke-width="2"></circle>
   <text id="pc" x="180" y="186" text-anchor="middle" fill="#efe6dc" font-size="16" font-weight="600"></text></g>
  <g id="drop" style="opacity:0"><path d="M180 60 C228 136 256 172 256 220 A76 76 0 0 1 104 220 C104 172 132 136 180 60 Z" fill="#ffd27a"></path>
   <text x="180" y="240" text-anchor="middle" fill="#1b130e" font-size="17" font-weight="600">{L['liquid']}</text></g>
 </svg>
 <div class=side>
  <div class=grid>{card(L['depth'], 'vz')}{card(L['temp'], 'vt')}{card(L['fs'], 'vf')}{card(L['co'], 'vx')}</div>
  <div class=cd><div id="sg" style="color:#ffc75a;font-weight:600"></div><div id="sd" style="margin-top:4px"></div></div>
  <div class=sm style="line-height:1.5">{L['legend']}</div>
 </div>
</div>
<div class=ctl><button id="pp" class=abtn></button><label for="sl" class=sm>{L['depth']}</label>
 <input id="sl" type="range" min="0" step="1" style="flex:1;accent-color:#f08a24"></div>"""
    style = ("<style>html,body{margin:0;background:transparent!important;color:#efe6dc;font:15px/1.45 Plex,sans-serif}"
             ".wrap{display:flex;gap:22px;align-items:center}.side{flex:1;display:flex;flex-direction:column;gap:12px;min-width:0}"
             ".grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}"
             ".cd{background:#231d1b;border-radius:8px;padding:10px 14px}.cl{color:#b5a798;font-size:13px}"
             ".cv{font-family:Shoulders,Anton,sans-serif;font-size:30px;font-weight:800;line-height:1.1}"
             ".sm{font-size:13px;color:#b5a798;fill:#b5a798}.ctl{display:flex;align-items:center;gap:14px;margin-top:8px}"
             ".abtn{font:600 14px Plex,sans-serif;color:#1b130e;background:#f08a24;border:0;border-radius:999px;"
             "min-width:96px;min-height:40px;cursor:pointer}.abtn:focus-visible{outline:2px solid #ffc75a;outline-offset:2px}"
             ".co{transform-origin:180px 180px;animation:co 1.6s ease-in infinite}"
             "@keyframes co{0%{opacity:0;transform:scale(1.15)}40%{opacity:1}100%{opacity:0;transform:scale(.92)}}"
             "@media (prefers-reduced-motion: reduce){.co{animation:none}}</style>")
    return ("<!doctype html><html><head><meta charset='utf-8'>" + css + style + "</head><body>" + body
            + "<script>" + JS.replace("__DATA__", json.dumps(d)).replace("__LAB__", json.dumps(L, ensure_ascii=False))
            + "</script></body></html>")
