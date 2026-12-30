r"""
03a — Tunelamento de Klein através de uma barreira retangular V0 (0 < x < D), com E = V0/2.

Como a barreira é uniforme em y, k_y é conservado e o problema 2D se reduz a um 1D por
valor de k_y:  H = g [S_x (-i d/dx) + S_y k_y] + V(x). Propaga-se um pacote largo da banda
superior (E = |k|) com split-operator 1D e mede-se T = P(x > D) após o espalhamento.

Comparações:
  * grafeno: matriz de transferência exata (continuidade do spinor de 2 componentes)
  * dice (spin-1): "super-Klein" — T = 1 para todo ângulo em E = V0/2
  * alpha-T3 intermediário e spin-3/2 (Rarita–Schwinger–Weyl, H = (2/3) S.k): exploratório
"""
import numpy as np

from _common import plt, savefig, save_json, C
import cliffordsplit as cs
from cliffordsplit.observables import probability_in

E0, V0, D = 1.0, 2.0, 8.0
L = 2400.0
dxs = (0.2, 0.1)          # duas resoluções -> extrapolação de Richardson (erro O(dx^2))
sigma, x0 = 50.0, -250.0
dt = 0.1                  # o passo cinético é exato; dt = 0.01 muda T em < 1e-5


def barrier(x):
    """Degrau abrupto numa grade DESLOCADA (pontos em (j+1/2)dx): as interfaces x = 0 e
    x = D ficam entre pontos e nenhum ponto tem V = V0/2.

    Cuidado com banda plana: a banda plana local fica em E = V(x). Um ponto com
    V(x) = E (p.ex. o truque de 'meio peso' V0/2 = E na borda) vira uma impureza
    ressonante, que segura parte do pacote no dice e destrói o super-Klein (ver 03_klein_borda.py)."""
    return np.where((x > 0) & (x < D), V0, 0.0)
angles = np.array([0, 10, 20, 30, 40, 50, 60, 70], dtype=float)


def make_kinetic(mats, g, ky, prop=None):
    prop = prop or cs.make_propagator(mats)
    return cs.AlgebraicKinetic(prop, lambda K, t=0.0: np.array([g * K[0], g * ky * np.ones_like(K[0])]))


models = {
    "grafeno (s=1/2)": (cs.pauli()[:2], 1.0, C["s12"]),
    "alpha-T3, alpha=0.5": (cs.alpha_t3_matrices(0.5), 1.0, C["at3"]),
    "dice (s=1)": (cs.alpha_t3_matrices(1.0), 1.0, C["s1"]),
    "spin-3/2 (RSW)": (cs.spin_matrices(1.5)[:2], 2.0 / 3.0, C["s32"]),
}


def transfer_graphene(E, ky, V0, D):
    """T exato para barreira retangular em grafeno (H = sigma.k + V)."""
    def chi(kx, Eloc):
        return np.array([1.0 + 0j, (kx + 1j * ky) / Eloc])

    q = np.sqrt(E ** 2 - ky ** 2 + 0j)
    qb = np.sqrt((E - V0) ** 2 - ky ** 2 + 0j)
    e1 = E
    e2 = E - V0
    # incógnitas: r, a, b, t
    M = np.zeros((4, 4), complex)
    rhs = np.zeros(4, complex)
    # x = 0
    M[0:2, 0] = chi(-q, e1)
    M[0:2, 1] = -chi(qb, e2)
    M[0:2, 2] = -chi(-qb, e2)
    rhs[0:2] = -chi(q, e1)
    # x = D
    M[2:4, 1] = chi(qb, e2) * np.exp(1j * qb * D)
    M[2:4, 2] = chi(-qb, e2) * np.exp(-1j * qb * D)
    M[2:4, 3] = -chi(q, e1) * np.exp(1j * q * D)
    sol = np.linalg.solve(M, rhs)
    return float(np.abs(sol[3]) ** 2)


results = {}
for name, (mats, g, col) in models.items():
    rows = []
    for ang in angles:
        ph = np.deg2rad(ang)
        kx0, ky = E0 * np.cos(ph), E0 * np.sin(ph)   # todas as bandas superiores têm E = |k|
        kin = make_kinetic(mats, g, ky)
        top = kin.dim - 1
        TR = []
        for dx in dxs:
            grid = cs.Grid((int(round(L / dx)),), dx, center=dx / 2)
            x = grid.x[0]
            psi = cs.wavepackets.band_packet(grid, kin, x0, sigma, kx0, top)
            so = cs.SplitOperator(grid, kin, dt, potential=barrier(x))
            n_steps = int(np.ceil((abs(x0) + 4 * sigma + 3 * D) / np.cos(ph) / dt))
            for _ in range(n_steps):
                psi = so.step(psi)
            TR.append((probability_in(grid, psi, x > D), probability_in(grid, psi, x < 0)))
        (T2, R2), (T1, R1) = TR
        T = (4 * T1 - T2) / 3          # Richardson
        R = (4 * R1 - R2) / 3
        row = dict(angulo=float(ang), T=T, R=R, preso=1 - T - R, T_dx01=T1, T_dx02=T2)
        if "grafeno" in name:
            env = cs.wavepackets.gaussian_envelope(grid, x0, sigma, kx0)
            A2 = np.abs(grid.fft(env)) ** 2
            kk = grid.k[0]
            sel = A2 > 1e-10 * A2.max()
            Tk = np.array([transfer_graphene(np.hypot(k, ky), ky, V0, D) for k in kk[sel]])
            row["T_exato_pacote"] = float(np.sum(A2[sel] * Tk) / np.sum(A2[sel]))
            row["T_exato_onda_plana"] = transfer_graphene(E0, ky, V0, D)
        rows.append(row)
        extra = f"  exato(pacote)={row['T_exato_pacote']:.5f}" if "T_exato_pacote" in row else ""
        print(f"{name:22s} phi={ang:4.0f}  T={T:.5f} (dx=0.1: {T1:.5f})  R={R:.5f}  preso={1-T-R:+.1e}{extra}", flush=True)
    results[name] = rows

save_json(dict(E0=E0, V0=V0, D=D, dx=list(dxs), dt=dt, sigma=sigma, resultados=results), "03_klein_1d.json")

# curva contínua exata do grafeno (onda plana)
phis = np.linspace(0, 80, 321)
T_graf = [transfer_graphene(E0, E0 * np.sin(np.deg2rad(p)), V0, D) for p in phis]

fig, ax = plt.subplots(figsize=(6.4, 3.6))
ax.plot(phis, T_graf, color=C["s12"], lw=1.0, alpha=0.6, label="grafeno: matriz de transferência")
for name, rows in results.items():
    col = models[name][2]
    ax.plot([r["angulo"] for r in rows], [r["T"] for r in rows], "o-", color=col, ms=4.5, lw=1.2, label=f"{name}: split-operator")
ax.plot([r["angulo"] for r in results["grafeno (s=1/2)"]], [r["T_exato_pacote"] for r in results["grafeno (s=1/2)"]],
        "x", color=C["ref"], ms=6, label="grafeno: exato, média sobre o pacote")
ax.set_xlabel("ângulo de incidência $\\gamma$ (graus)")
ax.set_ylabel("transmissão $T$")
ax.set_ylim(0, 1.05)
ax.set_title(f"Barreira $V_0$={V0:g}, $D$={D:g}, $E=V_0/2$")
ax.legend(frameon=False, fontsize=7.5, loc="lower left")
savefig(fig, "03a_klein_transmissao.png")
