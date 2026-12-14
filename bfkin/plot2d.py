"""Matplotlib drawings of a 2D run (dict from kinetic2d.to_dict): furnace section with a colour field,
cohesive zone, isotherms and gas-flow arrows; top gas across the radius; 1D vs 2D profiles."""
import numpy as np

FIELDS = {"T": ("Gas temperature (°C)", "inferno", 100, 2200), "t": ("Solid temperature (°C)", "inferno", 100, 2200),
          "fs": ("Reduction degree (–)", "cividis_r", 0, 1), "co": ("Local gas utilisation η_CO (–)", "Blues", 0, 0.62)}


def _grid(d, key, nx=60):
    """Field on a regular (xi, z) grid by linear interpolation between the ring centres."""
    xe = np.asarray(d["xe"]); xm = np.sqrt(0.5 * (xe[1:] ** 2 + xe[:-1] ** 2))
    F = np.asarray(d[key], float)
    xi = np.linspace(0, 1, nx)
    G = np.array([np.interp(xi, xm, F[:, k]) for k in range(F.shape[1])])     # (nz, nx)
    return xi, G


def section(ax, d, key="T", cohesive=True, isotherms=True, arrows=True, colorbar=True):
    z = np.asarray(d["z"]); R = np.asarray(d["R"])
    lab, cmap, lo, hi = FIELDS[key]
    xi, G = _grid(d, key)
    Xr = xi[None, :] * R[:, None]
    Zr = np.repeat(z[:, None], len(xi), axis=1)
    m = None
    for s in (-1, 1):
        m = ax.pcolormesh(s * Xr, Zr, G, cmap=cmap, vmin=lo, vmax=hi, shading="gouraud", rasterized=True)
    _, Gt = _grid(d, "t")
    if cohesive:
        for s in (-1, 1):
            ax.contourf(s * Xr, Zr, Gt, levels=[1200, 1400], colors=["white"], alpha=0.3)
            ax.contour(s * Xr, Zr, Gt, levels=[1200, 1400], colors="white", linewidths=1.6)
    if isotherms:
        for s in (-1, 1):
            cs = ax.contour(s * Xr, Zr, Gt, levels=[800, 1000], colors="white", linewidths=0.9, linestyles="--")
            if s > 0:
                ax.clabel(cs, fmt="%d °C", fontsize=7)
    if arrows:
        xe = np.asarray(d["xe"]); xm = np.sqrt(0.5 * (xe[1:] ** 2 + xe[:-1] ** 2))
        Gz = np.asarray(d["Gz"], float); Gr = np.asarray(d["Gr"], float)
        nr = len(xm)
        ks = np.arange(3, len(z) - 2, 6)
        mx = np.abs(Gz).max()
        for j in range(nr):
            vr = 0.5 * ((Gr[j - 1] if j > 0 else 0.0) + (Gr[j] if j < nr - 1 else 0.0))
            mag = np.hypot(vr[ks], Gz[j, ks]) + 1e-9
            L = 0.5 + 0.9 * np.sqrt(mag / mx)              # arrow length in m (grows with the mass flux)
            for s in (-1, 1):
                ax.quiver(s * xm[j] * R[ks], z[ks], s * vr[ks] / mag * L, -Gz[j, ks] / mag * L, color="white",
                          angles="xy", scale_units="xy", scale=1, width=0.005, headwidth=4, headlength=4)
    for s in (-1, 1):
        ax.plot(s * R, z, color="k", lw=2)
    ax.set_ylim(z[-1], 0)
    ax.set_aspect("equal")
    ax.set_xlabel("r (m)")
    ax.set_ylabel("Distance from stock line (m)")
    ax.set_title(lab, fontsize=10)
    if colorbar and m is not None:
        ax.figure.colorbar(m, ax=ax, shrink=0.8)
    return m


def top_gas(ax, d):
    xe = np.asarray(d["xe"]); xm = np.sqrt(0.5 * (xe[1:] ** 2 + xe[:-1] ** 2))
    ax.plot(xm, d["Ttop"], "o-", color="#d4452a", label="top gas temperature (2D)")
    if "Ttop1d" in d:
        ax.axhline(d["Ttop1d"], color="#d4452a", ls="--", lw=1, label="1D")
    ax.set_xlabel("r/R (centre → wall)"); ax.set_ylabel("Top gas temperature (°C)")
    ax2 = ax.twinx()
    ax2.plot(xm, d["eta_ring"], "s-", color="#1240e0", label="η_CO (2D)")
    if "eta1d" in d:
        ax2.axhline(d["eta1d"], color="#1240e0", ls="--", lw=1)
    ax2.set_ylabel("η_CO (–)")
    ax.set_xlim(0, 1)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="lower left")


def profiles(ax, d, key="T"):
    z = np.asarray(d["z"]); F = np.asarray(d[key], float); nr = F.shape[0]
    if key + "1d" in d:
        ax.plot(d[key + "1d"], z, "k--", label="1D model")
    ax.plot(F[0], z, color="#d4452a", label="2D centre ring")
    ax.plot(F[nr // 2], z, color="#e3a019", label="2D middle ring")
    ax.plot(F[-1], z, color="#1240e0", label="2D wall ring")
    ax.set_ylim(z[-1], 0)
    ax.set_ylabel("Distance from stock line (m)")
    ax.set_xlabel(FIELDS[key][0])
    ax.legend(fontsize=8)


# ------------------------------------------------------------------ layer-resolved gas flow (gas_model="layers")
def _mirror(F):
    return np.concatenate([F[:, ::-1], F], axis=1)


def layers_panels(axs, f, streams=True):
    """Four panels of the fine field f (dict from layers2d / Result2D.fine): burden layers, gas velocity with
    streamlines, pressure, gas temperature with streamlines."""
    from matplotlib.colors import ListedColormap
    rc, zc, Rz = (np.asarray(f[k], float) for k in ("rc", "zc", "Rz"))
    rc = np.linspace(rc[0], rc[-1], len(rc)); zc = np.linspace(zc[0], zc[-1], len(zc))   # exact spacing (streamplot)
    ins = np.asarray(f["inside"], bool)
    x = np.concatenate([-rc[::-1], rc])
    X, Z = np.meshgrid(x, zc)
    m = _mirror(ins)
    coke, soft, drip = (np.asarray(f[k], bool) for k in ("coke", "soft", "drip"))
    lay = np.where(drip, 2, np.where(coke, 1, 0)).astype(float)
    lay = np.where(soft, 3, lay)
    lay = np.where(ins, lay, np.nan)
    cm = ListedColormap(["#c2703d", "#3b3b3b", "#6b6b6b", "#f2c14e"])
    axs[0].pcolormesh(X, Z, _mirror(lay), cmap=cm, vmin=-0.5, vmax=3.5, shading="nearest", rasterized=True)
    axs[0].set_title("Layers: ore, coke,\nsoftened ore (yellow)", fontsize=9)
    Gr, Gz, p, Tg = (np.asarray(f[k], float) for k in ("Gr", "Gz", "p", "Tg"))
    rho = np.where(ins, p * 9.80665 * 28.5 / (8314.46 * np.maximum(Tg, 1.0)), 1.0)
    u = np.where(ins, np.hypot(Gr, Gz) / 3600.0 / rho, np.nan)
    U = np.where(m, _mirror(u), np.nan)
    pc = axs[1].pcolormesh(X, Z, U, cmap="viridis", vmin=0, vmax=np.nanpercentile(U, 98), shading="nearest",
                           rasterized=True)
    axs[1].figure.colorbar(pc, ax=axs[1], shrink=0.6, label="superficial gas velocity (m/s)")
    Vr = np.where(m, np.concatenate([-Gr[:, ::-1], Gr], axis=1), np.nan)
    Vz = np.where(m, _mirror(-Gz), np.nan)
    if streams:
        axs[1].streamplot(x, zc, Vr, Vz, color="white", density=1.3, linewidth=0.6, arrowsize=0.7)
    axs[1].set_title("Gas velocity,\nstreamlines", fontsize=9)
    P = np.where(m, _mirror(p) * 9.80665 / 1000, np.nan)
    pc = axs[2].pcolormesh(X, Z, P, cmap="cividis", shading="nearest", rasterized=True)
    axs[2].contour(X, Z, P, levels=12, colors="white", linewidths=0.6)
    axs[2].figure.colorbar(pc, ax=axs[2], shrink=0.6, label="gas pressure (kPa abs)")
    axs[2].set_title("Gas pressure\n(isobars)", fontsize=9)
    T = np.where(m, _mirror(Tg - 273.15), np.nan)
    pc = axs[3].pcolormesh(X, Z, T, cmap="inferno", vmin=100, vmax=2200, shading="nearest", rasterized=True)
    axs[3].figure.colorbar(pc, ax=axs[3], shrink=0.6, label="gas temperature (°C)")
    if streams:
        axs[3].streamplot(x, zc, Vr, Vz, color="white", density=0.9, linewidth=0.5, arrowsize=0.6)
    axs[3].set_title("Gas temperature,\ngas paths", fontsize=9)
    for a in axs:
        a.plot(Rz, zc, "k", lw=2); a.plot(-Rz, zc, "k", lw=2)
        a.set_ylim(zc[-1], 0); a.set_xlim(-Rz.max() - 0.1, Rz.max() + 0.1); a.set_aspect("equal")
        a.set_xlabel("r (m)")
    axs[0].set_ylabel("Distance from stock line (m)")
