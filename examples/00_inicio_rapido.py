"""
00 — Início rápido: um pacote de onda numa rede dice (pseudospin 1) passando por um
potencial gaussiano, com o propagador cinético em forma fechada (identidade cúbica).
"""
import numpy as np

from _common import plt, savefig
import cliffordsplit as cs
from cliffordsplit import materials as mat
from cliffordsplit.observables import density, position, band_populations

# 1) grade periódica 2D e material
grid = cs.Grid((256, 256), 0.5)                 # 256 x 256 pontos, dx = 0.5
kin = mat.dice(v=1.0)                            # H = v (kx Sx + ky Sy), spin 1
print(kin, "| espectro de n.S:", kin.prop.eigenvalues)

# 2) potencial escalar (pode ser também matricial: cs.AlgebraicPotential / cs.MatrixPotential)
X, Y = grid.X
V = 0.8 * np.exp(-(X ** 2 + Y ** 2) / 20)

# 3) pacote inicial na banda superior (índice 2 em ordem crescente de energia)
psi = cs.wavepackets.band_packet(grid, kin, center=(-25, 0), width=6.0, k0=(1.0, 0.0), bands=2)

# 4) split-operator (Strang); U(k) calculado uma vez, em forma fechada
so = cs.SplitOperator(grid, kin, dt=0.1, potential=V)
out = so.run(psi, n_steps=400, every=20,
             observables={"r": lambda p, t: position(grid, p)})
print("t final:", out["t"][-1], " <r> =", out["r"][-1])
print("populações (-, 0, +):", np.round(band_populations(grid, out["psi_final"], kin), 4))

fig, ax = plt.subplots(figsize=(4.2, 3.6))
ax.imshow(density(out["psi_final"]).T, origin="lower", extent=grid.extent, cmap="magma")
ax.contour(grid.x[0], grid.x[1], V.T, levels=[0.4], colors="w", linewidths=0.8)
ax.set_xlim(-60, 60); ax.set_ylim(-60, 60); ax.grid(False)
ax.set_title("dice: pacote após t = 40")
savefig(fig, "00_inicio_rapido.png")
