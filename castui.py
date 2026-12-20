"""
Drawing helpers for the "cast house" Streamlit front-end: furnace pictures (matplotlib -> PNG), small SVG charts and
the page style. Pure presentation: every number shown comes from the model results passed in.
"""
import base64
import io
import os
import re

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, PowerNorm, Normalize

HERE = os.path.dirname(os.path.abspath(__file__))

# ------------------------------------------------------------------------------------------------ palette
C = dict(slag="#231d1b", brick="#4a2a22", steel="#8c98a4", glow="#f08a24", hot="#ffc75a", cool="#9db4c8",
         txt="#efe6dc", dim="#a8998c", rule="#4a3f39", pale="#fff3c4", silver="#cfd3d6")

MOLTEN = LinearSegmentedColormap.from_list("molten", ["#1c1513", "#3d1a12", "#7a1f0e", "#c2410c", "#f08a24",
                                                      "#ffc75a", "#fff3c4"])
RUST = LinearSegmentedColormap.from_list("rust", ["#5a2414", "#8a3a1c", "#a8603a", "#9a8f86", "#cfd3d6"])
COOL = LinearSegmentedColormap.from_list("cool", ["#1c1513", "#2c3440", "#4f6378", "#9db4c8", "#e3edf5"])

FIELDS = {  # key: (label, short label, colormap, lo, hi, unit)
    "T": ("Gas temperature", "Gas temp.", MOLTEN, 80.0, 2200.0, "°C"),
    "t": ("Solid temperature", "Solid temp.", MOLTEN, 80.0, 2200.0, "°C"),
    "fs": ("Ore reduction", "Reduction", RUST, 0.0, 1.0, ""),
    "co": ("CO utilisation", "CO use", COOL, 0.0, 0.62, ""),
}


def norm(key):
    _, _, cm, lo, hi, _ = FIELDS[key]
    return PowerNorm(0.8, lo, hi) if cm is MOLTEN else Normalize(lo, hi)


# ------------------------------------------------------------------------------------------------ geometry
class Geo:
    """Furnace outline: radius R(z) at depths z (m below the stock line); picture extent with a margin."""

    def __init__(self, z, R):
        self.z = np.asarray(z, float); self.R = np.asarray(R, float)
        self.XL = float(self.R.max()) + 0.3
        self.Z0, self.Z1 = -0.3, float(self.z.max()) + 0.3

    def r(self, zv):
        return float(np.interp(zv, self.z, self.R))


def _png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", transparent=True)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _canvas(geo, pxm):
    fig = plt.figure(figsize=(2 * geo.XL / 10, (geo.Z1 - geo.Z0) / 10), dpi=10 * pxm)
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); fig.patch.set_alpha(0)
    ax.set_xlim(-geo.XL, geo.XL); ax.set_ylim(geo.Z1, geo.Z0)
    return fig, ax


def _shell(ax, geo, lw=3.2):
    zz = np.linspace(geo.z.min(), geo.z.max(), 300); Ri = np.interp(zz, geo.z, geo.R)
    for s in (-1, 1):
        ax.plot(s * Ri, zz, color=C["steel"], lw=lw, solid_capstyle="round")
    ax.plot([-Ri[0], Ri[0]], [zz[0]] * 2, color=C["steel"], lw=lw)
    ax.plot([-Ri[-1], Ri[-1]], [zz[-1]] * 2, color=C["steel"], lw=lw)


def _ring_grid(geo, xe, F, nx=241, nz=300):
    """Ring field F (n_r x nz_model, on geo.z) -> mirrored section on a regular grid (NaN outside)."""
    xe = np.asarray(xe, float); xm = np.sqrt(0.5 * (xe[1:] ** 2 + xe[:-1] ** 2))
    Rm = geo.R.max()
    x = np.linspace(-Rm, Rm, nx); zz = np.linspace(geo.z.min(), geo.z.max(), nz)
    Ri = np.interp(zz, geo.z, geo.R)
    F = np.asarray(F, float)
    Fz = np.array([np.interp(zz, geo.z, F[i]) for i in range(F.shape[0])])
    xi = np.abs(x)[None, :] / Ri[:, None]
    G = np.array([np.interp(xi[k], xm, Fz[:, k]) for k in range(nz)])
    G[xi > 1] = np.nan
    return x, zz, G


def furnace_rings(z, R, xe, F, key, tsol=None, pxm=50, shell_lw=3.2, contours=True):
    """PNG (base64) of a 2D ring field in the furnace outline. tsol: solid temperature (°C) for the cohesive-zone
    lines (1200 °C dashed, 1400 °C solid)."""
    geo = Geo(z, R)
    x, zz, G = _ring_grid(geo, xe, F)
    fig, ax = _canvas(geo, pxm)
    _, _, cm, lo, hi, _ = FIELDS[key]
    ax.imshow(G, extent=[x[0], x[-1], zz[-1], zz[0]], cmap=cm, norm=norm(key), interpolation="bilinear", aspect="auto")
    if tsol is not None and contours:
        _, _, Gt = _ring_grid(geo, xe, tsol)
        if np.nanmax(Gt) > 1200:
            ax.contour(x, zz, Gt, levels=[1200, 1400], colors=C["pale"], linewidths=1.1 * pxm / 50,
                       linestyles=["--", "-"])
    _shell(ax, geo, shell_lw)
    return _png(fig)


BANDS = [  # gas-temperature bands for the "colour bands" view: (low °C, high °C, colour)
    (-1e9, 400.0, "#3b1466"), (400.0, 600.0, "#6a1f8f"), (600.0, 800.0, "#a52d96"), (800.0, 1000.0, "#e0458a"),
    (1000.0, 1200.0, "#ff7058"), (1200.0, 1400.0, "#ffa64a"), (1400.0, 1e9, "#ffe08a")]


def band_name(lo, hi):
    return f"< {hi:.0f} °C" if lo < -1e8 else (f"> {lo:.0f} °C" if hi > 1e8 else f"{lo:.0f}–{hi:.0f} °C")


def furnace_bands(z, R, xe, F, pxm=50, shell_lw=3.2):
    """PNG (base64) of a ring field (°C) drawn as solid colour bands, one per BANDS interval."""
    geo = Geo(z, R)
    x, zz, G = _ring_grid(geo, xe, F)
    fig, ax = _canvas(geo, pxm)
    lev = [BANDS[0][0]] + [b[1] for b in BANDS]
    lev[0], lev[-1] = min(np.nanmin(G), 0.0) - 1.0, max(np.nanmax(G), 3000.0) + 1.0
    ax.contourf(x, zz, G, levels=lev, colors=[b[2] for b in BANDS])
    _shell(ax, geo, shell_lw)
    return _png(fig)


def band_labels(z, Fc):
    """(depth of the band's middle on the axis, name) for each band the centre ring passes through for ≥ 0.6 m."""
    z = np.asarray(z, float); Fc = np.asarray(Fc, float)
    zz = np.linspace(z.min(), z.max(), 600); f = np.interp(zz, z, Fc)
    out = []
    for lo, hi, col in BANDS:
        m = (f >= lo) & (f < hi)
        if m.any() and (zz[m].max() - zz[m].min()) >= 0.6:
            out.append((float(np.median(zz[m])), band_name(lo, hi), col))
    return out


def bands_key(width=430, label="Gas temperature"):
    sw = "".join(f'<span style="white-space:nowrap;margin-right:10px"><i style="display:inline-block;width:14px;height:10px;'
                 f'background:{c};margin-right:5px;vertical-align:-1px"></i>{band_name(lo, hi)}</span>' for lo, hi, c in BANDS)
    return f'<div class=cap style="width:{width}px">{label}<div style="margin-top:4px;line-height:1.7">{sw}</div></div>'


def furnace_column_bands(zg, Dg, z, F, pxm=50):
    """PNG of a 1D temperature profile F(z) (°C) drawn as flat colour bands across the furnace."""
    geo = Geo(zg, np.asarray(Dg) / 2)
    Rm = geo.R.max()
    x = np.linspace(-Rm, Rm, 121); zz = np.linspace(geo.z.min(), geo.z.max(), 400)
    Ri = np.interp(zz, geo.z, geo.R)
    G = np.repeat(np.interp(zz, z, F)[:, None], len(x), 1)
    G[np.abs(x)[None, :] > Ri[:, None]] = np.nan
    fig, ax = _canvas(geo, pxm)
    lev = [min(np.nanmin(G), 0.0) - 1.0] + [b[1] for b in BANDS[:-1]] + [max(np.nanmax(G), 3000.0) + 1.0]
    ax.contourf(x, zz, G, levels=lev, colors=[b[2] for b in BANDS])
    _shell(ax, geo)
    return _png(fig)


def furnace_column(zg, Dg, z, F, key="T", pxm=50):
    """PNG of a 1D profile F(z) filled across the furnace (radially uniform). zg, Dg: outline depths/diameters."""
    geo = Geo(zg, np.asarray(Dg) / 2)
    Rm = geo.R.max()
    x = np.linspace(-Rm, Rm, 121); zz = np.linspace(geo.z.min(), geo.z.max(), 300)
    Ri = np.interp(zz, geo.z, geo.R)
    G = np.repeat(np.interp(zz, z, F)[:, None], len(x), 1)
    G[np.abs(x)[None, :] > Ri[:, None]] = np.nan
    fig, ax = _canvas(geo, pxm)
    _, _, cm, lo, hi, _ = FIELDS[key]
    ax.imshow(G, extent=[x[0], x[-1], zz[-1], zz[0]], cmap=cm, norm=norm(key), interpolation="bilinear", aspect="auto")
    _shell(ax, geo)
    return _png(fig)


def _fine_xz(f):
    rc, zc = np.asarray(f["rc"], float), np.asarray(f["zc"], float)
    rc = np.linspace(rc[0], rc[-1], len(rc)); zc = np.linspace(zc[0], zc[-1], len(zc))
    return rc, zc, np.concatenate([-rc[::-1], rc])


def _mir(A):
    return np.concatenate([A[:, ::-1], A], axis=1)


def fine_pictures(f, z, R, pxm=50):
    """Three PNGs from the layer-resolved fine field: layers + gas paths, gas speed, gas pressure; and numbers."""
    geo = Geo(z, R)
    rc, zc, xx = _fine_xz(f)
    ins = np.asarray(f["inside"], bool); m = _mir(ins)
    coke, soft, drip = (np.asarray(f[k], bool) for k in ("coke", "soft", "drip"))
    lay = np.where(drip, 2, np.where(coke, 1, 0)).astype(float); lay = np.where(soft, 3, lay)
    lay = np.where(ins, lay, np.nan)
    Gr, Gz = np.asarray(f["Gr"], float), np.asarray(f["Gz"], float)
    Vr = np.where(m, np.concatenate([-Gr[:, ::-1], Gr], axis=1), np.nan); Vz = np.where(m, _mir(-Gz), np.nan)
    out = {}
    fig, ax = _canvas(geo, pxm)
    ax.pcolormesh(xx, zc, _mir(lay), cmap=ListedColormap(["#8a3d1f", "#2b2523", "#6b5a50", C["hot"]]),
                  vmin=-.5, vmax=3.5, shading="nearest", rasterized=True)
    _shell(ax, geo)
    out["layers_plain"] = _png(fig)
    fig, ax = _canvas(geo, pxm)
    ax.pcolormesh(xx, zc, _mir(lay), cmap=ListedColormap(["#8a3d1f", "#2b2523", "#6b5a50", C["hot"]]),
                  vmin=-.5, vmax=3.5, shading="nearest", rasterized=True)
    ax.streamplot(xx, zc, np.nan_to_num(Vr), np.nan_to_num(Vz), color=C["pale"], density=0.85, linewidth=0.8 * pxm / 50,
                  arrowsize=0.7)
    _shell(ax, geo)
    out["layers"] = _png(fig)
    Tg, p = np.asarray(f["Tg"], float), np.asarray(f["p"], float)
    rho = np.where(ins, p * 9.80665 * 28.5 / (8314.46 * np.maximum(Tg, 1)), 1)
    u = np.where(ins, np.hypot(Gr, Gz) / 3600 / rho, np.nan)
    umax = float(np.nanpercentile(u, 98))
    fig, ax = _canvas(geo, pxm)
    ax.pcolormesh(xx, zc, np.where(m, _mir(u), np.nan), cmap=COOL, vmin=0, vmax=umax, shading="nearest", rasterized=True)
    _shell(ax, geo)
    out["speed"] = _png(fig)
    P = np.where(m, _mir(p) * 9.80665 / 1000, np.nan)
    fig, ax = _canvas(geo, pxm)
    ax.pcolormesh(xx, zc, P, cmap=COOL, shading="nearest", rasterized=True)
    ax.contour(xx, zc, P, levels=10, colors="#e3edf5", linewidths=0.6)
    _shell(ax, geo)
    out["pressure"] = _png(fig)
    pin = p[ins] * 9.80665 / 1000
    out.update(umax=umax, pmax=float(np.nanmax(pin)), pmin=float(np.nanmin(pin)),
               soft_frac=float(soft[ins].mean()))
    return out


# ------------------------------------------------------------------------------------------------ html bits
def stage(width, height, inner):
    return f'<div class="stage" style="width:{width}px;height:{height}px">{inner}</div>'


class Place:
    """Position a furnace picture inside a stage (px) and convert depths / radii to stage coordinates."""

    def __init__(self, geo, left, top, height):
        self.g = geo; self.l = left; self.t = top; self.h = height
        self.k = height / (geo.Z1 - geo.Z0); self.w = 2 * geo.XL * self.k; self.cx = left + self.w / 2

    def img(self, b64, glow=True, extra=""):
        f = "filter:drop-shadow(0 0 55px rgba(240,138,36,.30));" if glow else ""
        return (f'<img src="data:image/png;base64,{b64}" style="position:absolute;left:{self.l:.0f}px;top:{self.t:.0f}px;'
                f'height:{self.h:.0f}px;{f}{extra}">')

    def y(self, zv):
        return self.t + (zv - self.g.Z0) * self.k

    def xr(self, zv, pad=0.45):
        return self.cx + (self.g.r(zv) + pad) * self.k

    def xl(self, zv, pad=0.45):
        return self.cx - (self.g.r(zv) + pad) * self.k

    def zones(self, side="r", H=None, names=("THROAT", "STACK", "BELLY", "BOSH", "HEARTH")):
        H = H or self.g.z.max()
        out = ""
        for n, f in zip(names, (0.04, 0.36, 0.685, 0.83, 0.975)):
            zv = f * H
            if side == "r":
                out += f'<div class=zone style="left:{self.xr(zv):.0f}px;top:{self.y(zv)-9:.0f}px">{n}</div>'
            else:
                out += (f'<div class=zone style="left:{self.xl(zv)-84:.0f}px;width:80px;text-align:right;'
                        f'top:{self.y(zv)-9:.0f}px">{n}</div>')
        return out


def at(left, top, html, width=None):
    w = f"width:{width}px;" if width else ""
    return f'<div style="position:absolute;left:{left:.0f}px;top:{top:.0f}px;{w}">{html}</div>'


def tick(left, top, width, color=None):
    c = f"background:{color};opacity:1;" if color else ""
    return f'<div class=tick style="left:{left:.0f}px;top:{top:.0f}px;width:{width:.0f}px;{c}"></div>'


def read(n, v, d="", color="", small=False):
    st = f' style="color:{color}"' if color else ""
    return (f'<div class="read"><div class=n>{n}</div><div class="v{" s" if small else ""}"{st}>{v}</div>'
            f'<div class=d>{d}</div></div>')


def colour_key(key, width=300, label=None):
    lab, _, cm, lo, hi, unit = FIELDS[key]
    lab = label or lab
    n = norm(key)
    vals = np.linspace(lo, hi, 9)
    stops = ",".join(f"rgb({int(255*a)},{int(255*b)},{int(255*c)}) {100*i/8:.0f}%"
                     for i, (a, b, c, _) in enumerate(cm(n(vals))))
    ticks = [lo, (lo + hi) / 2, hi]
    fmt = (lambda v: f"{v:.0f}") if hi > 10 else (lambda v: f"{v:.2g}")
    tk = "".join(f'<span style="position:absolute;left:{100*(t-lo)/(hi-lo):.0f}%;transform:translateX(-50%)">{fmt(t)}</span>'
                 for t in ticks)
    return (f'<div style="width:{width}px"><div class=cap>{lab}{" (" + unit + ")" if unit else ""}</div>'
            f'<div style="height:8px;border-radius:2px;margin:6px 0 4px;background:linear-gradient(90deg,{stops})"></div>'
            f'<div class=cap style="position:relative;height:16px">{tk}</div></div>')


def legend(items):
    return "".join(f'<span style="margin-right:14px;white-space:nowrap"><i style="display:inline-block;width:18px;height:0;'
                   f'border-top:{w}px {"dashed" if d else "solid"} {c};vertical-align:middle;margin-right:6px"></i>{n}</span>'
                   for n, c, w, d in items)


def _nice(lo, hi, n=4):
    span = hi - lo
    if span <= 0:
        return [lo]
    step = 10 ** np.floor(np.log10(span / n))
    for m in (1, 2, 2.5, 5, 10):
        if span / (m * step) <= n:
            step *= m; break
    a = np.ceil(lo / step) * step
    return [float(v) for v in np.arange(a, hi + step * 0.001, step)]


def _fmt(v):
    return f"{v:g}" if abs(v) < 1e4 else f"{v/1000:g}k"


def line_chart(W, H, series, xr=None, yr=None, xlab="", ylab="", ml=52, mb=40, mt=12, mr=16, marks="",
               xticks=None, yticks=None, dots=False):
    """series: list of (xs, ys, colour, width, dashed). Returns svg string and the scale functions."""
    xs_all = np.concatenate([np.asarray(s[0], float) for s in series])
    ys_all = np.concatenate([np.asarray(s[1], float) for s in series])
    if xr is None:
        xr = (xs_all.min(), xs_all.max())
    if yr is None:
        pad = 0.12 * (ys_all.max() - ys_all.min() or 1)
        yr = (ys_all.min() - pad, ys_all.max() + pad)
    pw, ph = W - ml - mr, H - mt - mb
    X = lambda v: ml + pw * (v - xr[0]) / (xr[1] - xr[0])
    Y = lambda v: mt + ph * (1 - (v - yr[0]) / (yr[1] - yr[0]))
    s = (f'<svg viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
         f'style="overflow:visible;max-width:100%;height:auto">')
    for v in (yticks if yticks is not None else _nice(*yr)):
        s += (f'<line x1="{ml}" x2="{W-mr}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{C["rule"]}" />'
              f'<text x="{ml-8}" y="{Y(v)+4:.1f}" fill="{C["dim"]}" font-size="11.5" text-anchor="end">{_fmt(v)}</text>')
    for v in (xticks if xticks is not None else _nice(*xr, n=5)):
        s += f'<text x="{X(v):.1f}" y="{H-mb+18}" fill="{C["dim"]}" font-size="11.5" text-anchor="middle">{_fmt(v)}</text>'
    for xs, ys, c, w, dash in series:
        pts = " L".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in zip(xs, ys))
        s += (f'<path d="M{pts}" fill="none" stroke="{c}" stroke-width="{w}" stroke-linejoin="round" '
              f'{"stroke-dasharray=" + chr(34) + "6 5" + chr(34) if dash else ""} />')
        if dots:
            s += "".join(f'<circle cx="{X(a):.1f}" cy="{Y(b):.1f}" r="4" fill="{C["slag"] if dash else c}" '
                         f'stroke="{c}" stroke-width="2" />' for a, b in zip(xs, ys))
    s += marks
    if xlab:
        s += f'<text x="{ml+pw/2:.0f}" y="{H-4}" fill="{C["dim"]}" font-size="12" text-anchor="middle">{xlab}</text>'
    if ylab:
        s += (f'<text x="12" y="{mt+ph/2:.0f}" fill="{C["dim"]}" font-size="12" text-anchor="middle" '
              f'transform="rotate(-90 12 {mt+ph/2:.0f})">{ylab}</text>')
    return s + "</svg>", X, Y


def depth_chart(W, H, zmax, z, series, xr, title, items, leg_h=18, bands=None, marks=True):
    """Profiles against depth, drawn on the same vertical scale as the furnace picture next to it.
    bands: (z0, z1, colour, tag) shaded behind the curves; z1 None = a dashed line at z0."""
    X = lambda v: 6 + (W - 12) * (v - xr[0]) / (xr[1] - xr[0])
    Yz = lambda v: H * v / zmax
    s = f'<svg width="{W}" height="{H+24}" style="overflow:visible">'
    for z0, z1, col, tag in (bands or []):
        if z1 is None:
            s += (f'<line x1="0" x2="{W}" y1="{Yz(z0):.1f}" y2="{Yz(z0):.1f}" stroke="{col}" stroke-width="1.6" '
                  f'stroke-dasharray="3 3" />')
            yt = Yz(z0) - 3; xt = W - 15
        else:
            s += (f'<rect x="0" y="{Yz(z0):.1f}" width="{W}" height="{max(Yz(z1) - Yz(z0), 2):.1f}" fill="{col}" '
                  f'fill-opacity=".16" stroke="{col}" stroke-opacity=".55" stroke-width="1" />')
            yt = Yz(z0) + 13; xt = 3
        if marks:
            s += f'<text x="{xt}" y="{yt:.1f}" fill="{col}" font-size="12" font-weight="700">{tag}</text>'
    for zz in np.arange(0, zmax + 0.01, 5):
        s += f'<line x1="0" x2="{W}" y1="{Yz(zz):.1f}" y2="{Yz(zz):.1f}" stroke="{C["rule"]}" />'
    for v in _nice(*xr, n=3):
        s += f'<text x="{X(v):.1f}" y="{H+18}" fill="{C["dim"]}" font-size="11.5" text-anchor="middle">{v:g}</text>'
    for ys, c, w, dash in series:
        pts = " L".join(f"{X(a):.1f},{Yz(b):.1f}" for a, b in zip(ys, z))
        s += (f'<path d="M{pts}" fill="none" stroke="{c}" stroke-width="{w}" '
              f'{"stroke-dasharray=" + chr(34) + "5 4" + chr(34) if dash else ""} />')
    s += "</svg>"
    return (f'<div style="width:{W}px"><div style="font-weight:600;margin-bottom:2px">{title}</div>'
            f'<div class=cap style="margin-bottom:10px;height:{leg_h}px;line-height:18px">{legend(items)}</div>{s}</div>')


def table(cols, rows, widths=None):
    h = "".join(f"<th>{c}</th>" for c in cols)
    b = "".join("<tr>" + "".join(f"<td>{v}</td>" for v in r) + "</tr>" for r in rows)
    return f'<table class=ctab><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>'


# ------------------------------------------------------------------------------------------------ run sheet, sources, overlays
def ticket(title, sub, rows):
    """Run sheet: a paper slip with the solver's numbers. rows: (label, value, ok) with ok True/False/None."""
    r = "".join(f'<div class=trow><span>{a}</span><span class="{"ok" if ok else ("bad" if ok is False else "")}">{b}</span></div>'
                for a, b, ok in rows)
    return f'<div class=ticket><div class=tt>{title}</div><div class=ts>{sub}</div>{r}</div>'


def src(text):
    """Small source line under an input (paper, figure, tested range)."""
    return f'<div class=src>{text}</div>'


def iso_paths(z, R, xe, tsol, levels=(400, 800, 1200)):
    """Isotherms of the solid temperature (degC) of a ring field as polylines (x, z) in metres."""
    geo = Geo(z, R)
    x, zz, G = _ring_grid(geo, xe, tsol, nx=161, nz=220)
    fig, ax = plt.subplots()
    out = []
    try:
        cs = ax.contour(x, zz, G, levels=list(levels))
        for lev, segs in zip(cs.levels, cs.allsegs):
            for sgm in segs:
                if len(sgm) > 4:
                    out.append((float(lev), np.round(sgm, 3).tolist()))
    finally:
        plt.close(fig)
    return out


def overlay(P, sizes=None, cz=None, iso=None, labels=None):
    """SVG drawn over a furnace picture: dimension lines (sizes: dict of depths/widths in m), cohesive-zone edges
    (cz: (r, z_soft, z_melt) arrays, m), isotherms (iso: from iso_paths). Coordinates through Place P."""
    labels = labels or {}
    X = lambda r: P.cx + r * P.k
    Y = lambda zv: P.y(zv)
    el = []
    if iso:
        for lev, pts in iso:
            d = "M" + " L".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in pts)
            el.append(f'<path d="{d}" fill="none" stroke="{C["pale"]}" stroke-opacity=".7" stroke-width="1.1" />')
        done = set()
        for lev, pts in iso:
            if lev in done:
                continue
            a, b = min(pts, key=lambda q: abs(q[0]))
            done.add(lev)
            el.append(f'<text x="{X(a):.1f}" y="{Y(b) - 4:.1f}" fill="{C["pale"]}" font-size="11" text-anchor="middle" '
                      f'paint-order="stroke" stroke="#231d1b" stroke-width="3">{lev:.0f} °C</text>')
    if cz is not None:
        r, zs, zm = (np.asarray(v, float) for v in cz)
        for zl, col in ((zs, C["hot"]), (zm, C["pale"])):
            ok = zl < 90
            if ok.sum() < 3:
                continue
            for sgn in (-1, 1):
                d = "M" + " L".join(f"{X(sgn * a):.1f},{Y(b):.1f}" for a, b in zip(r[ok], zl[ok]))
                el.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="2" stroke-dasharray="7 5" />')
    if sizes:
        st_ = C["silver"]
        def hdim(zv, w, lab):
            x0, x1, y = X(-w / 2), X(w / 2), Y(zv)
            el.append(f'<line x1="{x0:.1f}" x2="{x1:.1f}" y1="{y:.1f}" y2="{y:.1f}" stroke="{st_}" stroke-width="1" '
                      f'marker-start="url(#arw)" marker-end="url(#arw)" />'
                      f'<text x="{(x0 + x1) / 2:.1f}" y="{y - 5:.1f}" fill="{st_}" font-size="14" text-anchor="middle" '
                      f'font-family="Shoulders" font-weight="500" paint-order="stroke" stroke="#231d1b" stroke-width="4">{lab}</text>')
        for zv, w, lab in sizes.get("widths", []):
            hdim(zv, w, lab)
        if "height" in sizes:
            z0, z1, lab = sizes["height"]
            xh = P.l - 8
            el.append(f'<line x1="{xh:.1f}" x2="{xh:.1f}" y1="{Y(z0):.1f}" y2="{Y(z1):.1f}" stroke="{st_}" stroke-width="1" '
                      f'marker-start="url(#arw)" marker-end="url(#arw)" />'
                      f'<text transform="translate({xh - 7:.1f},{(Y(z0) + Y(z1)) / 2:.1f}) rotate(-90)" fill="{st_}" font-size="14" '
                      f'text-anchor="middle" font-family="Shoulders" font-weight="500">{lab}</text>')
    if not el:
        return ""
    defs = (f'<defs><marker id="arw" viewBox="0 0 8 8" refX="4" refY="4" markerWidth="7" markerHeight="7" '
            f'orient="auto-start-reverse"><path d="M0,0 L8,4 L0,8" fill="{C["silver"]}" /></marker></defs>')
    return (f'<svg width="{P.l + P.w + 40:.0f}" height="{P.t + P.h + 20:.0f}" style="position:absolute;left:0;top:0;'
            f'overflow:visible;pointer-events:none">{defs}{"".join(el)}</svg>')


# ------------------------------------------------------------------------------------------------ page style
def _font(name, file, w):
    p = os.path.join(HERE, "assets", "fonts", file)
    b = base64.b64encode(open(p, "rb").read()).decode()
    return f"@font-face{{font-family:'{name}';src:url(data:font/woff2;base64,{b}) format('woff2');font-weight:{w};font-display:block}}"


def css():
    fonts = (_font("Shoulders", "big-shoulders-display-latin-800-normal.woff2", 800)
             + _font("Shoulders", "big-shoulders-display-latin-500-normal.woff2", 500)
             + _font("Plex", "ibm-plex-sans-latin-400-normal.woff2", 400)
             + _font("Plex", "ibm-plex-sans-latin-600-normal.woff2", 600))
    return "<style>" + fonts + """
:root{--slag:#231d1b;--steel:#8c98a4;--glow:#f08a24;--hot:#ffc75a;--cool:#9db4c8;--txt:#efe6dc;--dim:#a8998c;--rule:#4a3f39}
.stApp{background-color:#231d1b;background-image:
  radial-gradient(ellipse 38% 72% at 58% 58%, #231d1b 30%, rgba(35,29,27,.62) 100%),
  linear-gradient(#1b1513 2px, transparent 2px), linear-gradient(90deg,#1b1513 2px, transparent 2px);
  background-size:100% 100%, 84px 34px, 84px 68px;background-attachment:fixed;}
.stApp{background-color:#2c201c}
header[data-testid="stHeader"], [data-testid="stToolbar"], .stAppDeployButton, #MainMenu, footer{display:none!important}
.block-container{padding:1.3rem 3rem 3rem!important;max-width:1560px!important}
.stApp, .stApp p, .stApp label, .stApp li, .stApp input, .stApp button, .stApp textarea, .stApp th, .stApp td,
.stMarkdown, .stMarkdown p, [data-testid="stWidgetLabel"] p{font-family:'Plex',sans-serif!important}
[data-testid="stWidgetLabel"] p{color:var(--dim)!important;font-size:13px!important}
.big{font-family:'Shoulders',sans-serif!important;font-weight:800;line-height:.86;letter-spacing:.3px;color:var(--txt);margin:0 0 18px 0;padding:0}
.lede{font-size:15px;line-height:1.55;color:var(--dim);max-width:440px;margin:0 0 22px 0}
.cap{font-size:12.5px;color:var(--dim);line-height:1.5}
.stage{position:relative;margin:0 auto 0 0;font-family:'Plex'}
.stage svg text{font-family:'Plex'}
.read .n{font-size:13px;color:var(--dim)}
.read .v{font-family:'Shoulders';font-weight:800;font-size:56px;line-height:1;color:var(--txt);white-space:nowrap}
.read .v.s{font-size:38px}
.read .d{font-size:12.5px;color:var(--dim)}
.tick{position:absolute;height:1px;background:var(--steel);opacity:.6}
.zone{position:absolute;font-family:'Shoulders';font-weight:500;font-size:14px;color:var(--steel);letter-spacing:1px}
.tl{display:grid;grid-template-columns:92px 1fr;gap:16px;padding:11px 0;border-top:1px solid var(--rule)}
.tl .y{font-family:'Shoulders';font-weight:800;font-size:32px;line-height:1}
.tl .w{font-weight:600;color:var(--txt)}
.sec{font-family:'Shoulders';font-weight:800;font-size:38px;color:var(--txt);margin:36px 0 6px;line-height:1}
table.ctab{border-collapse:collapse;width:100%;font-size:13.5px;color:var(--txt);border:0!important;display:table!important}
table.ctab th, table.ctab td{border-left:0!important;border-right:0!important;border-top:0!important;background:transparent!important}
table.ctab th{text-align:left;font-weight:400;color:var(--dim);font-size:12.5px;border-bottom:1px solid var(--steel);padding:8px 10px}
table.ctab td{border-bottom:1px solid var(--rule);padding:8px 10px;vertical-align:top}
table.ctab td:first-child{color:var(--txt);font-weight:600}
/* navigation: horizontal radio drawn as text links */
div[data-testid="stRadio"].nav, .navwrap div[role="radiogroup"]{gap:30px!important}
.st-key-page div[role="radiogroup"]{gap:28px!important;flex-wrap:wrap}
.st-key-page [data-testid="stRadioOption"]{padding:0 0 5px 0!important;margin:0!important;border-bottom:2px solid transparent;cursor:pointer}
.st-key-page [data-testid="stRadioOption"] > div > div:first-child{display:none!important}
.st-key-page [data-testid="stRadioOption"] p{color:var(--dim)!important;font-size:14px!important}
.st-key-page [data-testid="stRadioOption"]:hover p{color:var(--txt)!important}
.st-key-page [data-testid="stRadioOption"][data-selected="true"]{border-bottom-color:var(--glow)}
.st-key-page [data-testid="stRadioOption"][data-selected="true"] p{color:var(--txt)!important}
.navnote{text-align:right;color:var(--dim);font-size:14px;padding-top:2px}
/* buttons */
.stButton button[kind="primary"], .stDownloadButton button[kind="primary"]{background:var(--glow)!important;border:0!important;color:#231d1b!important;
  font-weight:600!important;border-radius:3px!important;padding:.55rem 1.4rem!important}
.stButton button[kind="primary"] p{color:#231d1b!important;font-weight:600!important;font-size:15px!important}
.stButton button[kind="secondary"], .stDownloadButton button{background:transparent!important;border:0!important;border-bottom:1px solid var(--dim)!important;
  border-radius:0!important;color:var(--txt)!important;padding:.3rem 0!important;min-height:0!important}
.stButton button[kind="secondary"]:hover, .stDownloadButton button:hover{border-bottom-color:var(--glow)!important;color:var(--hot)!important}
/* segmented controls */
[data-testid="stButtonGroup"] button{border-color:var(--rule)!important;background:transparent!important;color:var(--dim)!important}
[data-testid="stButtonGroup"] button[kind*="Active"], [data-testid="stButtonGroup"] button[aria-checked="true"]{background:var(--txt)!important;color:#231d1b!important}
[data-testid="stButtonGroup"] button[kind*="Active"] p, [data-testid="stButtonGroup"] button[aria-checked="true"] p{color:#231d1b!important;font-weight:600}
[data-testid="stButtonGroup"] button[data-selected="true"]{background:var(--txt)!important;color:#231d1b!important}
[data-testid="stButtonGroup"] button[data-selected="true"] p{color:#231d1b!important;font-weight:600}
[data-testid="stButtonGroup"] [role="toolbar"], [data-testid="stButtonGroup"] [role="radiogroup"]{flex-wrap:wrap;row-gap:4px}
[data-testid="stExpander"] details{border-color:var(--rule)!important;background:rgba(35,29,27,.6)}
[data-testid="stAlert"]{background:rgba(240,138,36,.10)!important;color:var(--txt)!important}
[data-testid="stStatusWidget"]{display:none}
.ticket{background:#efe6dc;color:#231d1b;padding:14px 18px 10px;margin:18px 0 6px;max-width:380px;
  -webkit-mask:radial-gradient(circle 5px at 50% 0,#0000 98%,#000) 0 0/14px 100%;mask:radial-gradient(circle 5px at 50% 0,#0000 98%,#000) 0 0/14px 100%}
.ticket .tt{font-family:'Shoulders';font-weight:800;font-size:23px;line-height:1.1}
.ticket .ts{font-size:12px;color:#6b5d52;margin-bottom:6px}
.ticket .trow{display:flex;justify-content:space-between;gap:12px;font-size:13px;padding:5px 0;border-top:1px solid #cdbfb1}
.ticket .trow:first-of-type{border-top:0}
.ticket .ok{color:#2f6b3a;font-weight:600}.ticket .bad{color:#a4400f;font-weight:600}
.src{font-size:11.5px;color:var(--dim);margin:-10px 0 12px 0;line-height:1.35}
.src b{color:var(--silver,#cfd3d6);font-weight:400}
.ledg{display:grid;grid-template-columns:150px 1fr 110px 1fr 250px;align-items:center}
.ledg.h{font-size:13px;color:var(--dim);border-bottom:1px solid var(--rule);padding-bottom:8px;margin-top:18px}
.ledg.r{padding:13px 0;border-bottom:1px solid #3a302b}
.ledg .nm{font-family:'Shoulders';font-weight:800;font-size:28px;line-height:1}.ledg .nm span{display:block;font:400 12px 'Plex';color:var(--dim)}
.ledg .bar{display:flex;height:15px}.ledg .bar.r{justify-content:flex-end}.ledg .bar div{height:15px;border-right:2px solid #231d1b}
.ledg .lb{font-size:11.5px;color:var(--dim);margin-top:6px}
.ledg .pv{text-align:center;border-left:2px solid var(--steel);border-right:2px solid var(--steel);margin:0 12px;padding:2px 0}
.ledg .gp{font-family:'Shoulders';font-weight:800;font-size:24px}
.ledg .nt{font-size:12px;color:var(--dim);padding-left:18px;line-height:1.4}

</style>"""


def svgfix(h):
    return re.sub(r'=([^\s"<>]+?)/>', r'=\1 />', h)


def sankey(ins, outs, title_mid="Furnace", W=1100, unit="kg", note_gap="not accounted"):
    """Mass-flow Sankey: ins / outs are lists of (label, value, colour). A gap band closes the smaller side."""
    tin, tout = sum(v for _, v, _ in ins), sum(v for _, v, _ in outs)
    outs = list(outs)
    if tin - tout > 0.5:
        outs.append((note_gap, tin - tout, "#5a4d45"))
    elif tout - tin > 0.5:
        ins = list(ins) + [(note_gap, tout - tin, "#5a4d45")]
    tot = max(tin, tout); k = 460.0 / tot; GAP, SLOT = 16, 48

    def stack(items):
        out, y = [], 40.0
        for it in items:
            h = max(it[1] * k, 2.0); out.append((y, y + h)); y = max(y + h + GAP, y + SLOT)
        return out
    L, R = stack(ins), stack(outs)
    hL = sum(max(v * k, 2) for _, v, _ in ins); hR = sum(max(v * k, 2) for _, v, _ in outs)
    mid = (40 + max(L[-1][1], R[-1][1])) / 2
    fy0, fy2 = mid - hL / 2, mid - hR / 2
    xL, xF1, xF2, xR = 300, W / 2 - 40, W / 2 + 40, W - 300

    def band(x1, a, b, x2, c, d, col):
        xm = (x1 + x2) / 2
        return (f'<path d="M{x1},{a:.1f} C{xm},{a:.1f} {xm},{c:.1f} {x2},{c:.1f} L{x2},{d:.1f} C{xm},{d:.1f} {xm},{b:.1f} '
                f'{x1},{b:.1f} Z" fill="{col}" fill-opacity="0.55"></path>')
    pct = lambda v: "<1" if 100 * v / tot < 0.5 else f"{100 * v / tot:.0f}"
    num = lambda v: f"{v:,.0f}".replace(",", "\u2009")
    s, y = [], fy0
    for (n, v, col), (a, b) in zip(ins, L):
        h = b - a; s.append(band(xL + 12, a, b, xF1, y, y + h, col))
        s.append(f'<rect x="{xL}" y="{a:.1f}" width="12" height="{h:.1f}" fill="{col}"></rect>')
        ty = (a + b) / 2
        s.append(f'<text x="{xL - 12}" y="{ty - 3:.1f}" text-anchor="end" fill="{C["txt"]}" font-size="16" font-weight="600">{n}</text>')
        s.append(f'<text x="{xL - 12}" y="{ty + 16:.1f}" text-anchor="end" fill="{C["dim"]}" font-size="14">{num(v)} {unit} · {pct(v)} %</text>')
        y += h
    y = fy2
    for (n, v, col), (a, b) in zip(outs, R):
        h = b - a; s.append(band(xF2, y, y + h, xR, a, b, col))
        s.append(f'<rect x="{xR}" y="{a:.1f}" width="12" height="{h:.1f}" fill="{col}"></rect>')
        ty = (a + b) / 2
        s.append(f'<text x="{xR + 24}" y="{ty - 3:.1f}" fill="{C["txt"]}" font-size="16" font-weight="600">{n}</text>')
        s.append(f'<text x="{xR + 24}" y="{ty + 16:.1f}" fill="{C["dim"]}" font-size="14">{num(v)} {unit} · {pct(v)} %</text>')
        y += h
    top, bot = min(fy0, fy2), max(fy0 + hL, fy2 + hR)
    s.insert(0, f'<rect x="{xF1}" y="{top - 14:.1f}" width="{xF2 - xF1}" height="{bot - top + 28:.1f}" rx="10" fill="#3a2a22" '
                f'stroke="#8c98a4" stroke-width="2"></rect>')
    s.append(f'<text x="{(xF1 + xF2) / 2}" y="{top - 24:.1f}" text-anchor="middle" fill="{C["hot"]}" font-size="16" '
             f'font-weight="600">{title_mid}</text>')
    Hs = int(max(L[-1][1], R[-1][1]) + 30)
    return (f'<svg viewBox="0 0 {W} {Hs}" width="100%" style="max-width:{W}px" role="img" '
            f'aria-label="Sankey diagram of the furnace mass balance" font-family="Plex, sans-serif">' + "".join(s) + "</svg>")


def hbars(rows, W=640, vmax=0.5, band=None, fmt="{:.2f}"):
    """Grouped horizontal bars: rows = [(name, [(value, colour, tag), ...])]; band = (lo, hi, text) shaded."""
    h = 34
    H = 30 + sum(len(b) * h + 14 for _, b in rows) + 26
    x0 = 170
    pw = W - x0 - 150
    X = lambda v: x0 + pw * v / vmax
    s = f'<svg viewBox="0 0 {W} {H}" width="{W}" height="{H}" style="max-width:100%;height:auto;overflow:visible">'
    if band:
        a, b, txt = band
        s += f'<rect x="{X(a):.1f}" y="18" width="{X(b) - X(a):.1f}" height="{H - 44}" fill="#7fc48d" opacity=".16"/>'
        s += f'<text x="{(X(a) + X(b)) / 2:.1f}" y="12" fill="#7fc48d" font-size="12" text-anchor="middle">{txt}</text>'
    for v in np.linspace(0, vmax, 6):
        s += f'<line x1="{X(v):.1f}" x2="{X(v):.1f}" y1="18" y2="{H - 26}" stroke="{C["rule"]}"/>'
        s += f'<text x="{X(v):.1f}" y="{H - 8}" fill="{C["dim"]}" font-size="11.5" text-anchor="middle">{v:.2f}</text>'
    y = 28
    for name, bars in rows:
        s += f'<text x="{x0 - 12}" y="{y + len(bars) * h / 2:.0f}" fill="{C["txt"]}" font-size="14" text-anchor="end">{name}</text>'
        for v, col, tag in bars:
            s += f'<rect x="{x0}" y="{y}" width="{max(X(v) - x0, 1):.1f}" height="{h - 8}" fill="{col}" rx="2"/>'
            s += f'<text x="{X(v) + 6:.1f}" y="{y + h / 2 + 1}" fill="{C["txt"]}" font-size="12.5">{fmt.format(v)} {tag}</text>'
            y += h
        y += 14
    return s + "</svg>"

