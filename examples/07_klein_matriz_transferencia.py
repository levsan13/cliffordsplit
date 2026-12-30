r"""
07 — Klein para pseudospin arbitrário com matriz de transferência (exata para barreira
retangular) e comparação com o split-operator (03_klein_1d).

Condição de contorno: S_x psi contínuo (spin semi-inteiro: psi inteiro; spin inteiro e
alpha-T3: só a imagem de S_x). Modos por um problema de autovalores reduzido
(cliffordsplit/transfer.py).

(gama é o ângulo de incidência; phi fica para o parâmetro do alpha-T3, tan(phi) = alpha.)
(A) T(gama) em E = V0/2: matriz de transferência (onda plana e média sobre o pacote) x split-operator.
(B) Mapas T(gama, E/V0) para grafeno, alpha-T3 (0.5), dice e spin-3/2.
(C) spin-3/2: transmissão/reflexão resolvida por canal (rápido |m| = 3/2, lento |m| = 1/2).
(D) Dependência com a largura D em gama = 30 graus.
"""
import json
import os

import numpy as np

from _common import plt, savefig, save_json, C, COLUNA, PAGINA, PAPER, RES_PT
import cliffordsplit as cs
from cliffordsplit.transfer import transmission, Region

plt.rcParams.update(PAPER)

E0, V0, D = 1.0, 2.0, 8.0
models = {
    "grafeno (s=1/2)": (cs.pauli()[:2], 1.0, C["s12"]),
    "alpha-T3, alpha=0.5": (cs.alpha_t3_matrices(0.5), 1.0, C["at3"]),
    "dice (s=1)": (cs.alpha_t3_matrices(1.0), 1.0, C["s1"]),
    "spin-3/2 (RSW)": (cs.spin_matrices(1.5)[:2], 2.0 / 3.0, C["s32"]),
}


def rotulo(name):
    """Nome do modelo como aparece na figura (os nomes de `models` são as chaves dos JSON)."""
    for de, para in [("alpha-T3, alpha=0.5", "$\\alpha$-T$_3$, $\\alpha$=0.5"), ("(s=", "($s$="), (" (RSW)", "")]:
        name = name.replace(de, para)
    return name


def T_barrier(mats, v, E, ky, V0=V0, D=D, detail=False):
    try:
        return transmission(mats, E, ky, Region(0, ky), [Region(V0, ky, D)], Region(0, ky), v=v, detail=detail)
    except (ValueError, np.linalg.LinAlgError):
        return (np.nan, np.nan, None) if detail else (np.nan, np.nan)


# ------------------------------------------------------------------ (A)
with open(os.path.join(RES_PT, "03_klein_1d.json"), encoding="utf-8") as f:
    so = json.load(f)
sigma = so["sigma"]
resA = {}
phis = np.linspace(0, 80, 401)
fig, ax = plt.subplots(figsize=(COLUNA, 2.2))
for name, (mats, v, col) in models.items():
    Tpw = [T_barrier(mats, v, E0, E0 * np.sin(np.deg2rad(p)))[0] for p in phis]
    ax.plot(phis, Tpw, color=col, label=rotulo(name))                                             # matriz de transferência
    rows = so["resultados"][name]
    dev = []
    for r in rows:
        ph = np.deg2rad(r["angulo"])
        kx0, ky = E0 * np.cos(ph), E0 * np.sin(ph)
        kk = kx0 + np.linspace(-5, 5, 61) / sigma
        wk = np.exp(-((kk - kx0) * sigma) ** 2)
        Tk = np.array([T_barrier(mats, v, np.hypot(k, ky), ky)[0] for k in kk])
        r["T_tm_pacote"] = float(np.sum(wk * Tk) / wk.sum())
        dev.append(abs(r["T"] - r["T_tm_pacote"]))
    resA[name] = dict(desvio_max=float(max(dev)), linhas=rows)
    ax.plot([r["angulo"] for r in rows], [r["T"] for r in rows], "o", ms=3.5, mfc="none", mew=0.8, color=col)   # 03_klein_1d
    print(f"(A) {name:22s} max |T_split - T_TM(pacote)| = {max(dev):.1e}")
ax.plot([], [], "o", ms=3.5, mfc="none", mew=0.8, color=C["ref"], label="split-operator")
ax.set_xlabel("ângulo de incidência $\\gamma$ (graus)")
ax.set_ylabel("$T$")
ax.set_ylim(0, 1.05)
ax.legend(loc="lower left", labelspacing=0.3)
savefig(fig, "07a_klein_tm_vs_split.png")

# ------------------------------------------------------------------ (B)
ang_g = np.linspace(0, 85, 86)
e_g = np.linspace(0.02, 1.5, 149)
maps = {}
for name, (mats, v, col) in models.items():
    Tm = np.full((len(e_g), len(ang_g)), np.nan)
    for i, e in enumerate(e_g * V0):
        if abs(e - V0) < 1e-6:
            continue
        for j, a in enumerate(ang_g):
            Tm[i, j] = T_barrier(mats, v, e, e * np.sin(np.deg2rad(a)))[0]
    maps[name] = Tm

fig, axs = plt.subplots(2, 2, figsize=(COLUNA, 2.63), sharex=True, sharey=True)
for ax, (name, Tm) in zip(axs.ravel(), maps.items()):
    im = ax.imshow(Tm, origin="lower", aspect="auto", extent=(0, 85, e_g[0], e_g[-1]), vmin=0, vmax=1,
                   cmap="viridis", interpolation="nearest")
    ax.axhline(0.5, color="w", lw=0.6, ls="--")
    ax.set_title(rotulo(name), pad=3)
    ax.set_xticks([0, 30, 60])
    ax.set_yticks([0.5, 1.0, 1.5])
    ax.grid(False)
for ax in axs[1]:
    ax.set_xlabel("$\\gamma$ (graus)")
for ax in axs[:, 0]:
    ax.set_ylabel("$E/V_0$")
fig.colorbar(im, ax=axs, shrink=0.9, aspect=25, label="$T$")
savefig(fig, "07b_mapas_transmissao.png")

# ------------------------------------------------------------------ (C)
mats32, v32, _ = models["spin-3/2 (RSW)"]
angC = np.linspace(0, 85, 171)
chan = {"T_rapido": [], "T_lento": [], "R_rapido": [], "R_lento": []}
for a in angC:
    ky = E0 * np.sin(np.deg2rad(a))
    T, R, d = T_barrier(mats32, v32, E0, ky, detail=True)
    it = np.argsort(np.abs(d["k_t"]))
    ir = np.argsort(np.abs(d["k_r"]))
    chan["T_rapido"].append(d["T_modos"][it[0]]); chan["T_lento"].append(d["T_modos"][it[1]])
    chan["R_rapido"].append(d["R_modos"][ir[0]]); chan["R_lento"].append(d["R_modos"][ir[1]])
chan = {k: np.array(v) for k, v in chan.items()}

# ------------------------------------------------------------------ (D)
Ds = np.linspace(0.5, 30, 300)
resD = {}
for name, (mats, v, col) in models.items():
    ky = E0 * np.sin(np.deg2rad(30))
    resD[name] = np.array([T_barrier(mats, v, E0, ky, D=d)[0] for d in Ds])

fig, axs = plt.subplots(1, 2, figsize=(PAGINA, 2.26))
ax = axs[0]
ax.plot(angC, chan["T_rapido"], color=C["s32"], label="$T$ banda rápida")
ax.plot(angC, chan["T_lento"], "--", color=C["s32"], label="$T$ banda lenta")
ax.plot(angC, chan["R_rapido"], color=C["grey"], label="$R$ banda rápida")
ax.plot(angC, chan["R_lento"], "--", color=C["grey"], label="$R$ banda lenta")
ax.set_xlabel("$\\gamma$ (graus)")
ax.set_ylabel("probabilidade")
ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
ax = axs[1]
for name, (mats, v, col) in models.items():
    ax.plot(Ds, resD[name], color=col, label=rotulo(name))
ax.set_xlabel("largura $D$")
ax.set_ylabel("$T$ ($\\gamma$ = 30°, $E=V_0/2$)")
ax.set_ylim(0, 1.05)
ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
savefig(fig, "07c_spin32_canais.png")

i30 = np.argmin(abs(angC - 30))
print(f"(C) spin-3/2, 30°: T_rápido={chan['T_rapido'][i30]:.4f}  T_lento={chan['T_lento'][i30]:.4f}  "
      f"R_rápido={chan['R_rapido'][i30]:.4f}  R_lento={chan['R_lento'][i30]:.4f}")
print(f"(D) dice: min T(D) = {np.nanmin(resD['dice (s=1)']):.12f};  spin-3/2: T(D) em [{np.nanmin(resD['spin-3/2 (RSW)']):.3f}, "
      f"{np.nanmax(resD['spin-3/2 (RSW)']):.3f}]")
save_json(dict(A=resA, C=dict(angulo=angC.tolist(), **{k: v.tolist() for k, v in chan.items()}),
               D=dict(D=Ds.tolist(), **{k: v.tolist() for k, v in resD.items()}),
               B_dice_min_T_em_E_V0_meio=float(np.nanmin(maps["dice (s=1)"][np.argmin(abs(e_g - 0.5))]))),
          "07_klein_matriz_transferencia.json")
