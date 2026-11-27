r"""
Matriz de transferência (exata para perfis constantes por partes) para Dirac–Weyl de
pseudospin arbitrário em 1D efetivo (k_y conservado):

    H = v [S_x (-i d/dx) + S_y q_y(x)] + V(x),   q_y(x) = k_y + xi A_y(x)  (momento cinético).

Condição de contorno. Integrando H psi = E psi através de um degrau:  S_x psi é contínuo.
  * spin semi-inteiro: S_x inversível  ->  psi inteiro contínuo;
  * spin inteiro / alpha-T3 / Lieb: S_x singular -> só a projeção na imagem de S_x é contínua;
    as componentes no núcleo são fixadas algebricamente (ex.: dice: psi_B e psi_A + psi_C).

Modos. Na base U que diagonaliza S_x = U diag(s) U^dagger, separa-se imagem (r) e núcleo (n).
Com A = U^dagger (E - V - v q_y S_y) U:
    chi_n = -A_nn^{-1} A_nr chi_r ,   (A_rr - A_rn A_nn^{-1} A_nr) chi_r = k v s_r chi_r ,
um problema de autovalores de dimensão rank(S_x) para os k_x permitidos. O fluxo de cada
modo é J = v chi_r^dagger diag(s_r) chi_r (só a imagem contribui).
"""
from __future__ import annotations

import numpy as np

__all__ = ["modes", "transmission", "Region"]


class Region:
    """Região homogênea: potencial V, momento transversal cinético qy e largura d (camadas)."""

    def __init__(self, V=0.0, qy=0.0, d=0.0):
        self.V, self.qy, self.d = float(V), float(qy), float(d)


def modes(mats, E, V, qy, v=1.0, tol=1e-10):
    """k_x permitidos, vetores (no espaço da imagem de S_x) e fluxos, numa região homogênea."""
    Sx, Sy = np.asarray(mats, dtype=complex)[:2]
    s, U = np.linalg.eigh(Sx)
    r = np.abs(s) > tol
    A = U.conj().T @ ((E - V) * np.eye(len(s)) - v * qy * Sy) @ U
    Arr = A[np.ix_(r, r)]
    if np.any(~r):
        Ann = A[np.ix_(~r, ~r)]
        if np.min(np.abs(np.linalg.eigvals(Ann))) < 1e-12:
            raise ValueError("Energia degenerada com a banda plana local (E = V): modos singulares.")
        Meff = Arr - A[np.ix_(r, ~r)] @ np.linalg.solve(Ann, A[np.ix_(~r, r)])
    else:
        Meff = Arr
    M = np.diag(1.0 / (v * s[r])) @ Meff
    k, e = np.linalg.eig(M)
    e = e / np.linalg.norm(e, axis=0)
    J = np.real(np.einsum("im,i,im->m", e.conj(), v * s[r], e))
    return k, e, J


def _split(k, J, tol=1e-9):
    """Índices dos modos 'para a direita' (propagantes com J>0 ou evanescentes com Im k>0)
    e 'para a esquerda'."""
    prop = np.abs(k.imag) < tol * (1 + np.abs(k.real))
    right = np.where(prop, J > 0, k.imag > 0)
    return np.where(right)[0], np.where(~right)[0], prop


def transmission(mats, E, ky, left, layers, right, v=1.0, incoming=None, detail=False):
    r"""Espalhamento por uma sequência de camadas.

    left, right : Region semi-infinitas (V, qy); layers: lista de Region com larguras d.
    incoming    : índice do modo incidente entre os propagantes para a direita da região
                  esquerda (padrão: o de menor |k|, i.e. a banda mais rápida).
    Devolve T, R (e, com detail=True, as transmissões/reflexões por modo).
    """
    regs = [left] + list(layers) + [right]
    data = [modes(mats, E, rg.V, rg.qy, v) for rg in regs]
    r_dim = data[0][0].size
    kL, eL, JL = data[0]
    rL, lL, pL = _split(kL, JL)
    kR, eR, JR = data[-1]
    rR, lR, pR = _split(kR, JR)
    if len(lL) != r_dim // 2 or len(rR) != r_dim // 2:
        raise ValueError("Contagem de modos inconsistente (energia num ponto singular?).")
    cand = [m for m in rL if pL[m]]
    if not cand:
        raise ValueError("Não há modo propagante incidente.")
    if incoming is None:
        m_in = min(cand, key=lambda m: abs(kL[m]))
    else:
        m_in = sorted(cand, key=lambda m: abs(kL[m]))[incoming]
    J_in = JL[m_in]

    # incógnitas: r (modos esq. de L), c_j (todos os modos de cada camada), t (modos dir. de R)
    n_layers = len(layers)
    nunk = len(lL) + r_dim * n_layers + len(rR)
    neq = r_dim * (n_layers + 1)
    Mat = np.zeros((neq, nunk), complex)
    rhs = np.zeros(neq, complex)
    xs = np.concatenate([[0.0], np.cumsum([ly.d for ly in layers])])
    off_layer = len(lL)
    off_t = len(lL) + r_dim * n_layers

    # referência de fase: modos com Im k >= 0 na borda esquerda da camada, Im k < 0 na direita
    def layer_cols(j, at_left):
        k, e, _ = data[j + 1]
        d = layers[j].d
        ph = np.where(k.imag >= 0, 1.0 if at_left else np.exp(1j * k * d),
                      np.exp(-1j * k * d) if at_left else 1.0)
        return e * ph

    for i, x0 in enumerate(xs):            # interface i em x = x0
        rows = slice(i * r_dim, (i + 1) * r_dim)
        # lado esquerdo da interface
        if i == 0:
            rhs[rows] -= eL[:, m_in] * np.exp(1j * kL[m_in] * 0.0)
            Mat[rows, 0:len(lL)] += eL[:, lL]
        else:
            j = i - 1
            Mat[rows, off_layer + j * r_dim: off_layer + (j + 1) * r_dim] += layer_cols(j, at_left=False)
        # lado direito da interface
        if i == n_layers:
            Mat[rows, off_t:] -= eR[:, rR]     # t referenciado em x = x_n
        else:
            Mat[rows, off_layer + i * r_dim: off_layer + (i + 1) * r_dim] -= layer_cols(i, at_left=True)
    sol = np.linalg.solve(Mat, rhs)
    rco, tco = sol[:len(lL)], sol[off_t:]
    Tm = np.where(pR[rR], np.abs(tco) ** 2 * JR[rR] / J_in, 0.0)
    Rm = np.where(pL[lL], np.abs(rco) ** 2 * np.abs(JL[lL]) / J_in, 0.0)
    T, R = float(Tm.sum()), float(Rm.sum())
    if detail:
        return T, R, dict(k_t=kR[rR], T_modos=Tm, k_r=kL[lL], R_modos=Rm, k_in=kL[m_in])
    return T, R
