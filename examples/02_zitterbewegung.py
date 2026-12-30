r"""
02 — Zitterbewegung (ZB) para pseudospin 1/2, 1, 3/2, 2 e para o modelo alpha-T3.

(A) Weyl SU(2) de spin-s, H = g v S.k (grafeno: g = 2, pois sigma = 2S), pacote gaussiano
    com spinor |m = s> (estado coerente) e k0 = k0 x. Pela equação de Heisenberg
    dS/dt = g v k x S, <S> precessiona como vetor clássico, e

        <y>(t) - y0 = - s sum_k |phi(k)|^2 (k_x/k^2) [1 - cos(g v |k| t)].

    Uma única frequência (espaçamento entre bandas vizinhas), amplitude proporcional a s.

(B) alpha-T3, spinor (1,0,0), tan(phi) = alpha. Para onda plana em k0 x:

        <v_y>(t) = - sin^2(2 phi) sin(k0 t) - cos^2(phi) cos(2 phi) sin(2 k0 t).

    Em alpha = 1 (dice, SU(2)) a componente 2k0 some: regra de seleção Delta m = +-1
    (S é operador vetorial; Wigner–Eckart). Para 0 < alpha < 1 a álgebra só é cúbica,
    não SU(2), e as duas frequências aparecem.

(C) spin-3/2 partindo de spinores NÃO coerentes: continua havendo só a frequência k0.
"""
from fractions import Fraction

import numpy as np

from _common import plt, savefig, save_json, C, COLUNA, PAGINA, PAPER
import cliffordsplit as cs
from cliffordsplit import materials as mat
from cliffordsplit.observables import position, spin_expectation

plt.rcParams.update(PAPER)

# ------------------------------------------------------------------ (A)
grid = cs.Grid((384, 384), 0.5)
sigma, k0 = 8.0, 2.0
dt, T = 0.1, 30.0
nsteps = int(round(T / dt))

cases_A = [
    ("pseudospin 1/2 (grafeno, $\\sigma\\cdot k$)", mat.graphene(), 0.5, 2.0, C["s12"]),
    ("pseudospin 1 (dice, $S\\cdot k$)", mat.spin_weyl(1), 1.0, 1.0, C["s1"]),
    ("pseudospin 3/2 ($S\\cdot k$)", mat.spin_weyl(1.5), 1.5, 1.0, C["s32"]),
    ("pseudospin 2 ($S\\cdot k$)", mat.spin_weyl(2), 2.0, 1.0, C["s2"]),
]

env = cs.wavepackets.gaussian_envelope(grid, (0, 0), sigma, (k0, 0))
w_k = np.abs(grid.fft(env)) ** 2
w_k /= w_k.sum()
KX, KY = grid.K
K2 = KX ** 2 + KY ** 2
KK = np.sqrt(K2)
ratio = np.where(K2 > 0, KX / np.where(K2 > 0, K2, 1), 0.0)

res_A = {}
for label, kin, s, g, col in cases_A:
    psi0 = cs.wavepackets.gaussian(grid, (0, 0), sigma, (k0, 0), np.eye(kin.dim)[0])
    so = cs.SplitOperator(grid, kin, dt)
    out = so.run(psi0, nsteps, {"r": lambda p, t: position(grid, p)})
    t = out["t"]
    y_num = out["r"][:, 1]
    x_num = out["r"][:, 0]
    y_an = np.array([-s * np.sum(w_k * ratio * (1 - np.cos(g * KK * tt))) for tt in t])
    res_A[label] = dict(t=t, y=y_num, x=x_num, y_an=y_an, col=col, s=s, g=g)
    print(f"(A) {label:38s} max|y_num - y_an| = {np.max(np.abs(y_num - y_an)):.2e}   "
          f"max|x - x0| = {np.max(np.abs(x_num)):.1e}")

fig, ax = plt.subplots(figsize=(COLUNA, 1.85))
for r in res_A.values():             # linhas: split-operator; círculos: solução analítica (precessão SU(2))
    ax.plot(r["t"], r["y"], color=r["col"])
    ax.plot(r["t"][::10], r["y_an"][::10], "o", ms=3, mfc="none", color=C["ref"], mew=0.6)
    ax.text(T + 0.9, r["y"][-1], f"$s$ = {Fraction(r['s'])}", color=r["col"], va="center")
ax.set_xlim(-0.6, T + 0.6)
ax.set_xlabel("$t$  ($\\hbar/v$ = 1)")
ax.set_ylabel("$\\langle y \\rangle(t)$")
savefig(fig, "02a_zb_spin_s.png")

# ------------------------------------------------------------------ (B)
gridB = cs.Grid((512, 512), 0.8)
sigB, k0B = 60.0, 1.0
dtB, TB = 0.1, 4 * np.pi
nB = int(round(TB / dtB))
alphas = np.linspace(0, 1, 11)


def fit_amplitudes(t, v, freqs):
    cols = [np.ones_like(t)]
    for f in freqs:
        cols += [np.sin(f * t), np.cos(f * t)]
    M = np.array(cols).T
    coef, *_ = np.linalg.lstsq(M, v, rcond=None)
    return coef[1::2]  # amplitudes dos senos


res_B = []
curves_B = {}
for a in alphas:
    kin = mat.alpha_t3(a)
    psi0 = cs.wavepackets.gaussian(gridB, (0, 0), sigB, (k0B, 0), [1, 0, 0])
    so = cs.SplitOperator(gridB, kin, dtB)
    vy_op = kin.mats[1:2]
    out = so.run(psi0, nB, {"vy": lambda p, t: spin_expectation(gridB, p, vy_op)[0]})
    t, vy = out["t"], out["vy"]
    a1, a2 = fit_amplitudes(t, vy, [k0B, 2 * k0B])
    phi = np.arctan(a)
    pred1, pred2 = -np.sin(2 * phi) ** 2, -np.cos(phi) ** 2 * np.cos(2 * phi)
    res_B.append(dict(alpha=float(a), A_k=float(a1), A_2k=float(a2), pred_k=float(pred1), pred_2k=float(pred2)))
    curves_B[round(a, 2)] = (t, vy, pred1 * np.sin(k0B * t) + pred2 * np.sin(2 * k0B * t))
    print(f"(B) alpha={a:.1f}:  A(k0) = {a1:+.4f} (prev. {pred1:+.4f})   A(2k0) = {a2:+.4f} (prev. {pred2:+.4f})")

fig, axs = plt.subplots(1, 2, figsize=(PAGINA, 2.35), width_ratios=[1.25, 1])
for a, col in [(0.0, C["s12"]), (0.5, C["at3"]), (1.0, C["s1"])]:
    t, vy, pw = curves_B[a]
    axs[0].plot(t, vy, color=col, label=f"$\\alpha$ = {a:g}")
    axs[0].plot(t[::4], pw[::4], "o", ms=3, mfc="none", color=C["ref"], mew=0.6)
axs[0].plot([], [], "o", ms=3, mfc="none", color=C["ref"], mew=0.6, label="onda plana (analítico)")
axs[0].set_xlabel("$t$")
axs[0].set_ylabel("$\\langle v_y \\rangle(t)/v$")
axs[0].legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
al = np.linspace(0, 1, 200)
ph = np.arctan(al)
for chave, mk, col, teoria, lab in [
        ("A_k", "o", C["s1"], np.sin(2 * ph) ** 2, "$|A(k_0)|$: $\\sin^2 2\\varphi$"),
        ("A_2k", "s", C["s12"], np.cos(ph) ** 2 * np.cos(2 * ph), "$|A(2k_0)|$: $\\cos^2\\varphi\\,\\cos 2\\varphi$")]:
    axs[1].plot(al, teoria, color=col)                                                      # linhas: teoria
    axs[1].plot([r["alpha"] for r in res_B], [-r[chave] for r in res_B], mk, color=col, ms=3.2)  # pontos: split-operator
    axs[1].plot([], [], mk + "-", color=col, ms=3.2, label=lab)
axs[1].set_xlabel("$\\alpha = \\tan\\varphi$")
axs[1].set_ylabel("amplitude da ZB")
axs[1].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0))       # fora dos eixos: as curvas ocupam o painel todo
savefig(fig, "02b_zb_alpha_t3.png")

# ------------------------------------------------------------------ (C)
kin = mat.spin_weyl(1.5)
rng = np.random.default_rng(5)
spinors = {"|3/2>": [1, 0, 0, 0], "|1/2>": [0, 1, 0, 0],
           "aleatório": rng.normal(size=4) + 1j * rng.normal(size=4)}
res_C = []
for name, chi in spinors.items():
    psi0 = cs.wavepackets.gaussian(gridB, (0, 0), sigB, (k0B, 0), chi)
    so = cs.SplitOperator(gridB, kin, dtB)
    out = so.run(psi0, nB, {"vy": lambda p, t: spin_expectation(gridB, p, kin.mats[1:2])[0]})
    amps = fit_amplitudes(out["t"], out["vy"], [k0B, 2 * k0B, 3 * k0B])
    res_C.append(dict(spinor=name, A_k=float(amps[0]), A_2k=float(amps[1]), A_3k=float(amps[2])))
    print(f"(C) spin-3/2, spinor {name:10s}: A(k0)={amps[0]:+.4f}  A(2k0)={amps[1]:+.1e}  A(3k0)={amps[2]:+.1e}")

save_json(dict(
    A={k: dict(max_erro=float(np.max(np.abs(v["y"] - v["y_an"]))), s=v["s"], g=v["g"]) for k, v in res_A.items()},
    B=res_B, C=res_C), "02_zitterbewegung.json")
