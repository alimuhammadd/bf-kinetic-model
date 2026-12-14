"""3D view of the 2D ring model.

The ring model is axisymmetric: every ring has one value all the way round. This module turns the r-z results
around the furnace axis for display only. A quarter is cut away so the two cut faces show the field inside,
the cohesive zone is drawn as two shells (softening top, melting bottom), and the wall as a faint shell.
Nothing here adds physics; it is a picture of the same numbers the 2D page shows.
"""
import numpy as np
import plotly.graph_objects as go

import castui as U

C = U.C
CUT = 1.5 * np.pi          # the drawn part runs from 0 to 270°, the quarter 270°-360° is cut away
LAYER_COLS = ["#8a3d1f", "#2b2523", "#6b5a50", C["hot"]]   # ore, coke, dripping zone, softened ore


def _scale(cm, n=11):
    return [[i / (n - 1), "rgb({},{},{})".format(*(int(255 * c) for c in cm(i / (n - 1))[:3]))] for i in range(n)]


def _ring_field(d, key, s):
    """Field `key` on depths z × radius fraction s, interpolated between the ring centres."""
    xe = np.asarray(d["xe"], float)
    xm = np.sqrt(0.5 * (xe[1:] ** 2 + xe[:-1] ** 2))
    A = np.asarray(d[key], float)                       # rings × levels
    return np.array([np.interp(s, xm, A[:, i]) for i in range(A.shape[1])])


def _plane(theta, r, zdepth, colour, **kw):
    """A cut face at angle theta: r and zdepth are 2D arrays (depth × radius)."""
    return go.Surface(x=r * np.cos(theta), y=r * np.sin(theta), z=-zdepth, surfacecolor=colour,
                      showscale=False, lighting=dict(ambient=0.9, diffuse=0.3, specular=0.05), hoverinfo="skip", **kw)


def _revolve(rad, depth, th0=0.0, th1=CUT, n=72):
    th = np.linspace(th0, th1, n)
    return (np.outer(rad, np.cos(th)), np.outer(rad, np.sin(th)), -np.repeat(np.asarray(depth)[:, None], n, axis=1))


def figure(d, f, field="layers", shells=True, labels=None, height=780):
    """Plotly figure. d: 2D run (dict), f: fine layer field (dict) or None, field: 'layers' or a key of U.FIELDS."""
    lab = labels or {}
    z = np.asarray(d["z"], float); R = np.asarray(d["R"], float)
    traces = []
    # ---- the two cut faces
    if field == "layers" and f is not None:
        rc = np.asarray(f["rc"], float); zc = np.asarray(f["zc"], float)
        ins = np.asarray(f["inside"], bool)
        coke, soft, drip = (np.asarray(f[k], bool) for k in ("coke", "soft", "drip"))
        code = np.where(soft, 3, np.where(drip, 2, np.where(coke, 1, 0))).astype(float)
        rr = np.repeat(rc[None, :], len(zc), axis=0); zz = np.repeat(zc[:, None], len(rc), axis=1)
        rr = np.where(ins, rr, np.nan); zz = np.where(ins, zz, np.nan)
        cs = [[0, LAYER_COLS[0]], [0.25, LAYER_COLS[0]], [0.25, LAYER_COLS[1]], [0.5, LAYER_COLS[1]],
              [0.5, LAYER_COLS[2]], [0.75, LAYER_COLS[2]], [0.75, LAYER_COLS[3]], [1, LAYER_COLS[3]]]
        for th in (0.0, CUT):
            traces.append(_plane(th, rr, zz, code, colorscale=cs, cmin=-0.5, cmax=3.5))
        top_val, top_cs, top_rng = None, None, None
    else:
        key = field if field in U.FIELDS else "T"
        _, _, cm, lo, hi, unit = U.FIELDS[key]
        nrm = U.norm(key)
        s = np.linspace(0, 1, 60)
        F = _ring_field(d, key, s)
        Fn = np.clip(nrm(F), 0, 1)
        rr = np.outer(R, s); zz = np.repeat(z[:, None], len(s), axis=1)
        cs = _scale(cm)
        for th in (0.0, CUT):
            traces.append(_plane(th, rr, zz, Fn, colorscale=cs, cmin=0, cmax=1))
        ticks = np.array([100, 500, 1000, 1500, 2000.]) if hi > 5 else np.linspace(lo, hi, 5)
        traces.append(go.Scatter3d(x=[None], y=[None], z=[None], mode="markers", hoverinfo="skip", showlegend=False,
                                   marker=dict(size=0.1, color=[0, 1], cmin=0, cmax=1, colorscale=cs, showscale=True,
                                               colorbar=dict(title=dict(text=lab.get("bar", ""), font=dict(color=C["txt"])),
                                                             tickvals=list(nrm(ticks)), tickfont=dict(color=C["txt"]),
                                                             ticktext=[f"{v:.0f}" if hi > 5 else f"{v:.2f}" for v in ticks],
                                                             len=0.55, thickness=14, x=1.0, outlinewidth=0))))
        # top surface: the field at the stock line across the throat
        th = np.linspace(0, CUT, 72)
        X = np.outer(R[0] * s, np.cos(th)); Y = np.outer(R[0] * s, np.sin(th)); Z = np.zeros_like(X)
        traces.append(go.Surface(x=X, y=Y, z=Z, surfacecolor=np.repeat(Fn[0][:, None], len(th), axis=1),
                                 colorscale=cs, cmin=0, cmax=1, showscale=False, hoverinfo="skip",
                                 lighting=dict(ambient=0.9, diffuse=0.3)))
    # ---- wall shell
    X, Y, Z = _revolve(R, z)
    traces.append(go.Surface(x=X, y=Y, z=Z, surfacecolor=np.zeros_like(X), colorscale=[[0, C["steel"]], [1, C["steel"]]],
                             showscale=False, opacity=0.13, hoverinfo="skip", lighting=dict(ambient=0.8, diffuse=0.5)))
    # outline: wall profile at both cut edges, and rings at stock line, belly and tuyere level
    for th in (0.0, CUT):
        traces.append(go.Scatter3d(x=np.r_[0, R * np.cos(th)], y=np.r_[0, R * np.sin(th)], z=np.r_[0, -z],
                                   mode="lines", line=dict(color=C["silver"], width=4), hoverinfo="skip", showlegend=False))
    ib = int(np.argmax(R)); thc = np.linspace(0, CUT, 90)
    for i in (0, ib, len(z) - 1):
        traces.append(go.Scatter3d(x=R[i] * np.cos(thc), y=R[i] * np.sin(thc), z=np.full_like(thc, -z[i]),
                                   mode="lines", line=dict(color=C["silver"], width=3), hoverinfo="skip", showlegend=False))
    traces.append(go.Scatter3d(x=[0, 0], y=[0, 0], z=[0.6, -z[-1] - 0.6], mode="lines", hoverinfo="skip", showlegend=False,
                               line=dict(color=C["dim"], width=2, dash="dash")))
    # ---- cohesive zone: softening (top) and melting (bottom) shells
    if shells:
        xe = np.asarray(d["xe"], float); xm = np.sqrt(0.5 * (xe[1:] ** 2 + xe[:-1] ** 2))
        cz = np.asarray(d["cz"], float)
        s = np.linspace(0, 1, 40)
        for k, (col, op) in enumerate([(C["hot"], 0.55), ("#c2410c", 0.45)]):
            dep = np.interp(s, xm, cz[:, k])
            rad = s * np.interp(dep, z, R)
            X, Y, Z = _revolve(rad, dep)
            traces.append(go.Surface(x=X, y=Y, z=Z, surfacecolor=np.zeros_like(X), colorscale=[[0, col], [1, col]],
                                     showscale=False, opacity=op, hoverinfo="skip",
                                     lighting=dict(ambient=0.7, diffuse=0.6, specular=0.2)))
    # ---- labels in the scene
    ann = [dict(x=R[0] * 1.15, y=0, z=0, text=lab.get("sl", "stock line")),
           dict(x=R[-1] * 1.25, y=0, z=-z[-1], text=lab.get("tl", "tuyere level")),
           dict(x=R[ib] * 1.2, y=0, z=-z[ib], text=lab.get("belly", "belly"))]
    if shells:
        ann.append(dict(x=0, y=0, z=-float(np.asarray(d["cz"])[0][0]) + 0.3, text=lab.get("cz", "cohesive zone")))
    ann = [dict(a, showarrow=False, font=dict(color=C["txt"], size=13), xanchor="left") for a in ann]
    ax = dict(visible=False, showbackground=False)
    fig = go.Figure(traces)
    fig.update_layout(
        height=height, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor=C["slag"], showlegend=False,
        scene=dict(xaxis=ax, yaxis=ax, zaxis=ax, aspectmode="manual", bgcolor=C["slag"], annotations=ann,
                   aspectratio=dict(x=2 * R.max() / z[-1], y=2 * R.max() / z[-1], z=1),
                   camera=dict(eye=dict(x=1.0, y=-0.75, z=0.36), center=dict(x=0, y=0, z=-0.02))))
    return fig
