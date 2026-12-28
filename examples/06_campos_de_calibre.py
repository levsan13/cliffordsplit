r"""
06 — Campos de calibre no split-operator: H = v S.(k + A(r)) separa-se em v S.k (espaço k)
e v S.A(r) (espaço real, LOCAL), ambos exponenciados com a mesma forma fechada.

(A) Níveis de Landau. Disco de campo uniforme B (com anel compensador, fluxo total nulo).
    Espectro da autocorrelação C(t) = <psi(0)|psi(t)> comparado com os níveis exatos
    (diagonalização no espaço de Fock). Para alpha-T3: E_n = +-sqrt(2B(n + sin^2 phi)).

(B) Filtro de vale por strain. Faixa de campo pseudo-magnético B_s (sinal oposto em K e K').
    Com k_y conservado, a transmissão só é possível se |k_y + xi Phi| <= E/v do outro lado
    (Phi = B_s W). Split-operator 1D vs matriz de transferência (faixa fatiada em camadas).

(C) Instantâneo 2D: K refletido, K' transmitido.
"""
import numpy as np

from _common import plt, savefig, save_json, C
import cliffordsplit as cs
from cliffordsplit import materials as mat
from cliffordsplit.gauge import magnetic_disk_A, landau_strip_A, minimal_coupling, landau_levels
from cliffordsplit.observables import density, probability_in
from cliffordsplit.transfer import transmission, Region

# =============================================================== (A) níveis de Landau
B0 = 0.1
gridA = cs.Grid((256, 256), 0.5)
XA, YA = gridA.X
Ax, Ay, Bmap = magnetic_disk_A(XA, YA, B0, R1=40.0, R2=56.0)
dtA, TA = 0.1, 400.0
nA = int(round(TA / dtA))
rng = np.random.default_rng(11)

casesA = [
    ("grafeno (1/2)", mat.graphene(), cs.pauli()[:2], C["s12"]),
    ("$\\alpha$-T$_3$ ($\\alpha$=0.5)", mat.alpha_t3(0.5), cs.alpha_t3_matrices(0.5), C["at3"]),
    ("dice (1)", mat.dice(), cs.alpha_t3_matrices(1.0), C["s1"]),
    ("spin-3/2", mat.spin_weyl(1.5), cs.spin_matrices(1.5)[:2], C["s32"]),
]
Egrid = np.linspace(-1.1, 1.1, 2201)
resA = {}
specs = {}
for name, kin, mats, col in casesA:
    chi = rng.normal(size=kin.dim) + 1j * rng.normal(size=kin.dim)
    psi0 = cs.wavepackets.gaussian(gridA, (0, 0), 3.0, (0, 0), chi)
    so = cs.SplitOperator(gridA, kin, dtA, potential=minimal_coupling(kin, (Ax, Ay)))
    Ct = []
    psi = psi0
    for i in range(nA + 1):
        if i:
            psi = so.step(psi)
        Ct.append(np.sum(np.conj(psi0) * psi) * gridA.dV)
    Ct = np.array(Ct)
    t = np.arange(nA + 1) * dtA
    win = np.hanning(2 * len(t))[len(t):]          # meia janela de Hann (decai até t = T)
    S = np.abs(np.exp(1j * np.outer(Egrid, t)) @ (Ct * win)) * dtA
    S /= S.max()
    exact = landau_levels(mats, B0, nmax=240)
    exact = exact[np.abs(exact) < 1.05]
    # picos numéricos: máximos locais acima de 2% do máximo
    pk = np.where((S[1:-1] > S[:-2]) & (S[1:-1] > S[2:]) & (S[1:-1] > 0.02))[0] + 1
    Epk = Egrid[pk]
    # cada pico numérico deve cair sobre um nível exato: distância ao nível mais próximo
    dev = [float(np.min(np.abs(exact - e))) for e in Epk]
    resA[name] = dict(niveis_exatos=exact.tolist(), picos=Epk.tolist(), desvio_max=max(dev) if dev else None,
                      n_picos=len(dev))
    specs[name] = (S, exact, col)
    print(f"(A) {name:28s} níveis exatos |E|<1.05: {len(exact):3d}  picos: {len(dev):3d}  "
          f"max distância pico-nível = {max(dev):.1e}", flush=True)

fig, axs = plt.subplots(len(casesA), 1, figsize=(7.0, 1.55 * len(casesA)), sharex=True)
for ax, (name, (S, exact, col)) in zip(axs, specs.items()):
    for e in exact:
        ax.axvline(e, color=C["grey"], lw=0.6, ls=":")
    ax.plot(Egrid, S, color=col, lw=1.2)
    ax.set_yticks([])
    ax.set_ylim(0, 1.08)
    ax.text(0.01, 0.82, name, transform=ax.transAxes, fontsize=8.5)
    ax.grid(False)
axs[-1].set_xlabel("$E$ (unidades de $\\hbar v/\\ell$),  $B$ = %g" % B0)
axs[0].set_title("Espectro de $\\langle\\psi(0)|\\psi(t)\\rangle$ num disco de campo uniforme; "
                 "linhas pontilhadas: níveis de Landau exatos", fontsize=9)
fig.tight_layout()
savefig(fig, "06a_niveis_landau.png")

# =============================================================== (B) filtro de vale (1D, k_y conservado)
E0 = 1.0
Bs, x1, x2 = 0.05, 0.0, 10.0
Phi = Bs * (x2 - x1)                     # 0.5
L, dx = 2400.0, 0.2
grid1 = cs.Grid((int(L / dx),), dx)
x = grid1.x[0]
Ay1, _ = landau_strip_A(x, Bs, x1, x2)
sigma, x0, dt = 50.0, -250.0, 0.1
angles = np.arange(-60, 61, 10, dtype=float)
models = [("grafeno", cs.pauli()[:2], C["s12"]), ("dice", cs.alpha_t3_matrices(1.0), C["s1"])]


def kinetic_1d(mats, valley, ky):
    prop = cs.make_propagator(mats)
    return cs.AlgebraicKinetic(prop, lambda K, t=0.0: np.array([valley * K[0], ky * np.ones_like(K[0])]))


def tm_strip(mats, valley, ky, E=E0, nslices=200):
    """Matriz de transferência com a faixa fatiada (A_y linear -> constante por fatia).
    Vale xi: H = xi k_x S_x + (k_y + xi A_y) S_y  ->  geradores (xi S_x, S_y)."""
    mv = np.array([valley * mats[0], mats[1]])
    edges = np.linspace(x1, x2, nslices + 1)
    mids = (edges[:-1] + edges[1:]) / 2
    layers = [Region(0.0, ky + valley * Bs * (m - x1), edges[1] - edges[0]) for m in mids]
    try:
        return transmission(mv, E, ky, Region(0, ky), layers, Region(0, ky + valley * Phi))[0]
    except ValueError:          # sem modo propagante do outro lado -> reflexão total
        return 0.0


resB = {}
for mname, mats, col in models:
    for valley in (+1, -1):
        rows = []
        for ang in angles:
            ph = np.deg2rad(ang)
            kx0, ky = E0 * np.cos(ph), E0 * np.sin(ph)      # v_x = k_x/|k| > 0 nos DOIS vales
            kin = kinetic_1d(mats, valley, ky)
            pot = minimal_coupling(kin, (np.zeros_like(Ay1), Ay1), valley=valley, pseudo=True)
            psi = cs.wavepackets.band_packet(grid1, kin, x0, sigma, kx0, kin.dim - 1)
            so = cs.SplitOperator(grid1, kin, dt, potential=pot)
            nst = int(np.ceil((abs(x0) + 4 * sigma + 3 * (x2 - x1)) / np.cos(ph) / dt))
            for _ in range(nst):
                psi = so.step(psi)
            T = probability_in(grid1, psi, (x > x2) & (x < 900))
            # matriz de transferência: onda plana e média sobre a distribuição em k_x do pacote
            kk = kx0 + np.linspace(-5, 5, 201) / sigma        # amostragem fina: T(k) é íngreme no limiar
            wk = np.exp(-((kk - kx0) * sigma) ** 2)
            Tk = np.array([tm_strip(mats, valley, ky, E=np.hypot(k, ky), nslices=100) for k in kk])
            Ttm = float(np.sum(wk * Tk) / wk.sum())
            rows.append(dict(angulo=float(ang), T_split=T, T_tm_pacote=Ttm, T_tm_onda_plana=tm_strip(mats, valley, ky)))
            vl = "K " if valley > 0 else "K'"
            print(f"(B) {mname:8s} vale {vl} phi={ang:+4.0f}  T_split={T:.4f}  T_TM(pacote)={Ttm:.4f}", flush=True)
        resB[f"{mname} {'K' if valley > 0 else 'Kp'}"] = rows

# figuras (B) e (C) no tamanho real de uma coluna do paper (3,4 pol), com letras de 7 a 8 pt
COLUNA = {"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
          "legend.fontsize": 7, "savefig.dpi": 600}
plt.rcParams.update(COLUNA)

fig, axs = plt.subplots(2, 1, figsize=(3.4, 3.1), sharex=True)
phis = np.linspace(-80, 80, 321)
for ax, (mname, mats, col) in zip(axs, models):
    for valley, ls, mk, lab in [(+1, "-", "o", "K"), (-1, "--", "s", "K'")]:
        cor = col if valley > 0 else C["ref"]
        Tc = [tm_strip(mats, valley, E0 * np.sin(np.deg2rad(p)), nslices=100) for p in phis]
        rows = resB[f"{mname} {'K' if valley > 0 else 'Kp'}"]
        ax.plot(phis, Tc, ls, color=cor, lw=1.1)                                  # matriz de transferência
        ax.plot([r["angulo"] for r in rows], [r["T_split"] for r in rows], mk, ms=3.5, mfc="none", mew=0.8,
                color=cor)                                                        # split-operator
        ax.plot([], [], ls, marker=mk, ms=3.5, mfc="none", mew=0.8, lw=1.1, color=cor, label=f"vale {lab}")
    lim = np.rad2deg(np.arcsin(1 - Phi / E0))
    ax.axvspan(lim, 90, color=col, alpha=0.08, lw=0)
    ax.axvspan(-90, -lim, color=C["ref"], alpha=0.06, lw=0)
    ax.set_xlim(-80, 80)
    ax.set_title(mname, pad=3)
    ax.set_ylabel("transmissão")
    ax.legend(frameon=False, loc="center")
axs[-1].set_xlabel("ângulo de incidência $\\varphi$ (graus)")
fig.tight_layout(pad=0.3)
savefig(fig, "06b_filtro_vale.png")

# =============================================================== (C) instantâneo 2D (grafeno)
grid2 = cs.Grid((768, 512), 0.5)
X2, Y2 = grid2.X
Ay2, _ = landau_strip_A(grid2.x[0], Bs, x1, x2)
Ay2 = np.broadcast_to(Ay2[:, None], grid2.shape)
ang = np.deg2rad(40)
frames = {}
resC = {}
for valley in (+1, -1):
    kin = mat.graphene(valley=valley)
    pot = minimal_coupling(kin, (np.zeros(grid2.shape), Ay2), valley=valley, pseudo=True)
    psi = cs.wavepackets.band_packet(grid2, kin, (-70, -60), 15.0, (E0 * np.cos(ang), E0 * np.sin(ang)), 1)
    so = cs.SplitOperator(grid2, kin, 0.1, potential=pot)
    for _ in range(1800):
        psi = so.step(psi)
    frames[valley] = density(psi)
    resC["K" if valley > 0 else "Kp"] = probability_in(grid2, psi, X2 > x2)
    print(f"(C) vale {'K ' if valley > 0 else 'Kp'}: T = {resC['K' if valley > 0 else 'Kp']:.3f}", flush=True)

fig, axs = plt.subplots(1, 2, figsize=(3.4, 1.95), sharey=True)
for ax, valley, lab in [(axs[0], +1, "K"), (axs[1], -1, "K'")]:
    ax.imshow(frames[valley].T, origin="lower", extent=grid2.extent, cmap="magma", aspect="equal")
    ax.axvspan(x1, x2, color="white", alpha=0.18, lw=0)
    ax.set_xlim(-130, 130); ax.set_ylim(-128, 128); ax.grid(False)
    ax.set_xticks([-100, 0, 100]); ax.set_yticks([-100, 0, 100])
    ax.set_title(f"vale {lab}: T = {resC['K' if valley > 0 else 'Kp']:.2f}", pad=3)
    ax.set_xlabel("$x$", labelpad=1)
axs[0].set_ylabel("$y$", labelpad=0)
fig.tight_layout(pad=0.3)
savefig(fig, "06c_filtro_vale_2d.png")

save_json(dict(A=dict(B=B0, casos=resA), B=dict(Bs=Bs, W=x2 - x1, Phi=Phi, E=E0, resultados=resB), C=resC),
          "06_campos_de_calibre.json")
