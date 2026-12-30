r"""
03c — Barreira com um ponto da grade em V = E: por que a grade de 03_klein_1d.py é deslocada.

A banda plana local fica em E = V(x). Com E = V0/2, a amostragem da borda em "meio peso" (V = V0/2 no
ponto que cai sobre a interface) põe uma banda plana exatamente na energia do pacote. Esse ponto age como
uma camada de espessura dx com V = E: no dice ela vira uma impureza ressonante, que segura parte do pacote
e destrói o super-Klein. O grafeno não tem banda plana e quase não muda.

Para o grafeno e o dice, em cada ângulo de incidência:
  * grade deslocada (interfaces entre pontos): valores de results/03_klein_1d.json, com o mesmo dx
  * meio peso, split-operator: T, R e a parte ainda presa na barreira no fim da simulação
  * meio peso, matriz de transferência: camadas de espessura dx com V = V0/2 nas duas bordas, com média sobre
    o pacote. É o valor depois de um tempo longo, quando a parte presa já saiu.
"""
import json
import os

import numpy as np

from _common import save_json, RES_PT
import cliffordsplit as cs
from cliffordsplit.observables import probability_in
from cliffordsplit.transfer import transmission, Region

with open(os.path.join(RES_PT, "03_klein_1d.json"), encoding="utf-8") as f:
    ref = json.load(f)
E0, V0, D, sigma, dt = (ref[k] for k in ("E0", "V0", "D", "sigma", "dt"))
L, x0, dx = 2400.0, -250.0, 0.2          # mesma caixa e mesmo pacote de 03_klein_1d.py, na grade de dx = 0,2
models = {"grafeno (s=1/2)": cs.pauli()[:2], "dice (s=1)": cs.alpha_t3_matrices(1.0)}

grid = cs.Grid((int(round(L / dx)),), dx)        # os pontos caem em x = 0 e x = D
x = grid.x[0]
borda = np.isclose(x, 0) | np.isclose(x, D)
V = np.where((x > 0) & (x < D) & ~borda, V0, 0.0) + np.where(borda, V0 / 2, 0.0)


def split(mats, kx0, ky, n_steps):
    kin = cs.AlgebraicKinetic(cs.make_propagator(mats), lambda K, t=0.0: np.array([K[0], ky * np.ones_like(K[0])]))
    psi = cs.wavepackets.band_packet(grid, kin, x0, sigma, kx0, kin.dim - 1)
    so = cs.SplitOperator(grid, kin, dt, potential=V)
    for _ in range(n_steps):
        psi = so.step(psi)
    return probability_in(grid, psi, x > D + dx / 2), probability_in(grid, psi, x < -dx / 2)


def tm_packet(mats, kx0, ky, n=400):
    """T médio sobre o pacote. n é par para nenhum ponto cair em E = V0/2, onde a camada da borda é singular."""
    kk = kx0 + np.linspace(-5, 5, n) / sigma
    wk = np.exp(-((kk - kx0) * sigma) ** 2)
    out = Region(0, ky)
    layers = [Region(V0 / 2, ky, dx), Region(V0, ky, D - dx), Region(V0 / 2, ky, dx)]
    Tk = np.array([transmission(mats, np.hypot(k, ky), ky, out, layers, out)[0] for k in kk])
    return float(np.sum(wk * Tk) / wk.sum())


results = {}
for name, mats in models.items():
    rows = []
    for r in ref["resultados"][name]:
        g = np.deg2rad(r["angulo"])
        kx0, ky = E0 * np.cos(g), E0 * np.sin(g)
        n_steps = int(np.ceil((abs(x0) + 4 * sigma + 3 * D) / np.cos(g) / dt))
        T, R = split(mats, kx0, ky, n_steps)
        rows.append(dict(angulo=r["angulo"], T_deslocada=r["T_dx02"], T_meio_peso=T, R_meio_peso=R,
                         preso=1 - T - R, T_tm_meio_peso=tm_packet(mats, kx0, ky)))
        print(f"{name:16s} {r['angulo']:3.0f} graus  deslocada: T={r['T_dx02']:.4f}  meio peso: T={T:.4f} R={R:.4f} "
              f"preso={1 - T - R:.4f}  T(camada, tempo longo)={rows[-1]['T_tm_meio_peso']:.4f}", flush=True)
    results[name] = rows

save_json(dict(E0=E0, V0=V0, D=D, dx=dx, dt=dt, sigma=sigma, resultados=results), "03_klein_borda.json")
