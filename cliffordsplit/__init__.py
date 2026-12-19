r"""cliffordsplit — split-operator generalizado para Hamiltonianos tipo Dirac–Weyl

    H(k) = eps0(k) I + w(k).S ,

com o propagador U = exp(-i dt H/hbar) em forma fechada a partir da identidade
polinomial satisfeita pelos geradores S:

    Clifford (pseudospin 1/2, Gamma 4x4) ...  (n.S)^2 = 1
    DKP / spin-1 / alpha-T3 / Lieb .......  (n.S)^3 = n.S
    spin-s ................................  prod_m (n.S - m) = 0
"""
from .algebras import *          # noqa: F401,F403
from .propagators import *       # noqa: F401,F403
from .grid import Grid
from .kinetic import AlgebraicKinetic, MatrixKinetic
from .potentials import ScalarPotential, AlgebraicPotential, MatrixPotential
from .split_operator import SplitOperator
from .backend import to_device, to_host
from . import materials, wavepackets, observables, gauge, transfer, backend

__version__ = "0.1.0"
