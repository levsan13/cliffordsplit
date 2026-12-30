r"""
05 — Hamiltoniano dependente do tempo: alpha-T3 sob um pulso de radiação linearmente
polarizado (acoplamento mínimo k -> k + A(t), e = hbar = v = 1):

    H(k, t) = S(alpha).(k + A(t)),   A(t) = A0 sin^2(pi t/Tp) sin(Omega t) y .

Aqui U(k, t) precisa ser recalculado a cada passo -> é onde a forma fechada mais
importa. Para campo uniforme cada k evolui de forma independente; usamos k0 = x.

Regra de seleção: o acoplamento é linear em S. Para alpha = 1 (SU(2), dice) só há
transições Delta m = +-1:  + -> 0 em Omega = k0; + -> - (Omega = 2k0) é PROIBIDA.
Para 0 < alpha < 1 a álgebra é apenas cúbica e + -> - aparece com
|<-|S_y|+>|^2 = cos^2(2 phi), enquanto |<0|S_y|+>|^2 = sin^2(2 phi)/2.
(Mesmos elementos de matriz que controlam as frequências da Zitterbewegung.)
"""
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"          # tempos medidos com uma thread; precisa vir antes do numpy

import numpy as np

from _common import plt, savefig, save_json, Timer, C, PAGINA, PAPER, maquina
import cliffordsplit as cs
from cliffordsplit.observables import band_populations

plt.rcParams.update(PAPER)

A0, Tp, dt = 0.01, 80.0, 0.02
k0 = 1.0
Omegas = np.linspace(0.3, 2.6, 116)
alphas = [0.5, 1.0]


def A_y(t, Om):
    return A0 * np.sin(np.pi * t / Tp) ** 2 * np.sin(Om * t) * (t < Tp)


def kinetic(alpha, Om):
    prop = cs.IsospectralPropagator(cs.alpha_t3_matrices(alpha))
    w = lambda K, t=0.0: np.array([K[0], K[1] + A_y(t, Om)])
    return cs.AlgebraicKinetic(prop, w, time_dependent=True, name=f"alpha-T3 {alpha}")


def run_single_k(alpha, Om):
    kin = kinetic(alpha, Om)
    K = [np.array([[k0]]), np.array([[0.0]])]
    H0 = kin.prop.hamiltonian(np.array([K[0], K[1]]))[:, :, 0, 0]
    e, V = np.linalg.eigh(H0)
    psi = V[:, 2].copy()                       # banda + (E = +k0)
    n = int(round(Tp / dt))
    for i in range(n):
        U = kin.propagator(K, dt, i * dt)[:, :, 0, 0]   # ponto médio i*dt + dt/2
        psi = U @ psi
    return np.abs(np.conj(V).T @ psi) ** 2       # populações (-, 0, +)


def first_order(Om, dE, M2):
    t = np.linspace(0, Tp, 4001)
    f = A_y(t, Om) * np.exp(1j * dE * t)
    return M2 * np.abs(np.trapezoid(f, t)) ** 2


res = {}
for a in alphas:
    pops = np.array([run_single_k(a, Om) for Om in Omegas])
    phi = np.arctan(a)
    pred_0 = np.array([first_order(Om, k0, np.sin(2 * phi) ** 2 / 2) for Om in Omegas])
    pred_m = np.array([first_order(Om, 2 * k0, np.cos(2 * phi) ** 2) for Om in Omegas])
    res[a] = dict(P_menos=pops[:, 0], P_plana=pops[:, 1], pred_plana=pred_0, pred_menos=pred_m)
    i1, i2 = np.argmin(abs(Omegas - k0)), np.argmin(abs(Omegas - 2 * k0))
    print(f"alpha={a}: P_plana(Om=k0)={pops[i1,1]:.3e} (1a ordem {pred_0[i1]:.3e});  "
          f"P_-(Om=2k0)={pops[i2,0]:.3e} (1a ordem {pred_m[i2]:.3e})")

fig, axs = plt.subplots(1, 2, figsize=(PAGINA, 2.26), sharey=True)
for ax, a in zip(axs, alphas):
    r = res[a]
    ax.semilogy(Omegas, r["P_plana"] + 1e-14, color=C["s1"], label="banda plana (0)")
    ax.semilogy(Omegas, r["P_menos"] + 1e-14, color=C["s12"], label="banda inferior (−)")
    ax.semilogy(Omegas, r["pred_plana"] + 1e-14, ":", color=C["ref"], lw=0.8, label="1ª ordem")
    if a < 1:
        ax.semilogy(Omegas, r["pred_menos"] + 1e-14, ":", color=C["ref"], lw=0.8)
    ax.set_xlabel("$\\Omega / v k_0$")
    ax.set_title(f"$\\alpha$ = {a:g}" + ("  (SU(2): $+\\to-$ proibida)" if a == 1 else "  (só cúbica)"))
    ax.set_ylim(1e-9, 6e-2)
axs[0].set_ylabel("população final")
axs[1].legend(loc="upper right")
savefig(fig, "05_pulso_alpha_t3.png")

# ---- o mesmo problema numa grade 2D, com o SplitOperator (U(k,t) recalculado a cada passo)
grid = cs.Grid((128, 128), 1.0)
timing = {}
for label, make in [("forma fechada (Sylvester)", lambda a: cs.IsospectralPropagator(cs.alpha_t3_matrices(a))),
                    ("diagonalização (eigh)", lambda a: cs.EighPropagator(cs.alpha_t3_matrices(a)))]:
    prop = make(0.5)
    kin = cs.AlgebraicKinetic(prop, lambda K, t=0.0: np.array([K[0], K[1] + A_y(t, k0) * 50]), time_dependent=True)
    psi = cs.wavepackets.band_packet(grid, kin, (0, 0), 15.0, (k0, 0), 2)
    so = cs.SplitOperator(grid, kin, 0.05)
    n = int(round(Tp / 0.05))
    with Timer() as tm:
        for i in range(n):
            psi = so.step(psi, i * 0.05)
    pops = band_populations(grid, psi, kin, t=Tp)
    timing[label] = dict(segundos=tm.dt, por_passo_ms=1e3 * tm.dt / n, populacoes=pops.tolist())
    print(f"2D {label:28s}: {1e3*tm.dt/n:.2f} ms/passo, populações (-,0,+) = {np.round(pops, 4)}")

save_json(dict(A0=A0, Tp=Tp, dt=dt, k0=k0, Omega=Omegas.tolist(),
               resultados={str(a): {k: np.asarray(v).tolist() for k, v in r.items()} for a, r in res.items()},
               grade_2d=timing, maquina=maquina()), "05_campo_dependente_tempo.json")
