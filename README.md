# cliffordsplit — split-operator generalizado para Dirac–Weyl de pseudospin arbitrário

Autor: S. L. N. dos Santos — Departamento de Física, Universidade Federal do Ceará (UFC), Campus do Pici,
60455-900 Fortaleza, Ceará, Brasil

Propagação numérica de pacotes de onda para Hamiltonianos

$$H(\mathbf k) = \varepsilon_0(\mathbf k)\,I + \mathbf S\cdot\mathbf w(\mathbf k),$$

com o passo cinético $U(\mathbf k)=e^{-i\Delta t H/\hbar}$ calculado **em forma fechada** a partir da
identidade polinomial satisfeita pelos geradores $\mathbf S$:

| geradores | identidade ($X=\hat{\mathbf n}\cdot\mathbf S$) | propagador | exemplos |
|---|---|---|---|
| Clifford (Pauli, Γ 4×4) | $X^2=1$ | $\cos\theta - i\sin\theta\,X$ | grafeno, BHZ, Dirac 4×4, Luttinger (quadrupolos) |
| cúbica / DKP | $X^3=X$ | $1 - i\sin\theta\,X + (\cos\theta-1)X^2$ | dice (spin 1), Lieb, α-T₃ (todo α) |
| spin $s$ | $\prod_m (X-m)=0$ | Sylvester, ou $\mathrm{Sym}^{2s}$ do rotor de Clifford | spin 3/2 (Rarita–Schwinger–Weyl), spin 2, ... |
| espectro ±E₁, ±E₂ | $H^4-(E_1^2+E_2^2)H^2+E_1^2E_2^2=0$ | fórmula biquadrática | bicamada de grafeno (SU(4) não-Clifford) |
| qualquer | — | diagonalização em lote (referência) | — |

A teoria completa está em **[docs/split_operator_clifford.pdf](docs/split_operator_clifford.pdf)**
(fonte Typst: `docs/split_operator_clifford.typ`).

## Estrutura

```
cliffordsplit/          pacote
  algebras.py           geradores (Pauli, spin-s, Γ de Cl(n), α-T3, Lieb, Luttinger, BHZ) e testes de identidade
  propagators.py        Clifford, Isospectral (Sylvester), SpinRotation (Sym^{2s}), Biquadratic, Eigh
  kinetic.py            termo cinético H0(k,t): AlgebraicKinetic (w.S) e MatrixKinetic (matriz)
  materials.py          catálogo: graphene, alpha_t3, dice, lieb, spin_weyl, bhz, luttinger_2d, dirac_4x4, bilayer_graphene
  potentials.py         ScalarPotential, AlgebraicPotential (m(r).M, mesma forma fechada), MatrixPotential
  split_operator.py     SplitOperator (Strang; suporta H0 e V dependentes do tempo)
  wavepackets.py        pacotes gaussianos e pacotes projetados numa banda
  observables.py        norma, posição, <M>, populações de banda
  gauge.py              campos de calibre: disco magnético, faixa de Landau, acoplamento mínimo (real/strain), níveis de Landau exatos
  transfer.py           matriz de transferência para pseudospin arbitrário (condição de contorno: S_x psi contínuo)
tests/                  28 testes (álgebras, propagadores vs expm, ordem 2, A(t) vs RK4, calibre, matriz de transferência)
examples/               00..07: início rápido, validação/custo, Zitterbewegung, Klein 1D/2D, convergência, pulso,
                        campos de calibre (Landau, filtro de vale), Klein por matriz de transferência
figures/  results/      saídas dos exemplos (PNG, JSON); figures/en e results/en: versão em inglês (paper)
docs/                   notas teóricas em português (Typst -> PDF)
paper/                  manuscrito em inglês (LaTeX/REVTeX -> PDF), números gerados de results/*.json
.github/workflows/      CI: roda os testes a cada push
```

Os PDFs de bibliografia de terceiros na raiz e em `paper prioritarios/` ficam fora do repositório
(`.gitignore`), por direitos autorais.

## Uso

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -e ".[examples]"
.\.venv\Scripts\python -m unittest discover -s tests -v
cd examples; ..\.venv\Scripts\python 00_inicio_rapido.py
```

### Reproduzir figuras, notas e paper

```powershell
cd examples
..\.venv\Scripts\python run_all.py                  # figuras e dados em português (~1 h)
$env:CLIFFORD_LANG = "en"; ..\.venv\Scripts\python run_all.py 02 03_klein_2d 04 05 06 07; Remove-Item Env:CLIFFORD_LANG
cd ..
typst compile --root . docs/split_operator_clifford.typ docs/split_operator_clifford.pdf
cd paper
..\.venv\Scripts\python make_numbers.py              # results/*.json -> numbers.tex, table_cost.tex
tectonic -X compile main.tex                          # ou: pdflatex, bibtex, pdflatex, pdflatex
```

Todos os números citados nas notas e no paper vêm dos JSON em `results/`: as notas os leem na compilação
(Typst) e o paper via `paper/numbers.tex`, gerado por `make_numbers.py`.

```python
import numpy as np, cliffordsplit as cs
from cliffordsplit import materials as mat

grid = cs.Grid((256, 256), 0.5)
kin  = mat.spin_weyl(1.5)                       # H = v(kx Sx + ky Sy), spin 3/2
psi  = cs.wavepackets.band_packet(grid, kin, (-20, 0), 6.0, (1.0, 0.0), bands=3)
so   = cs.SplitOperator(grid, kin, dt=0.1, potential=0.5*np.exp(-(grid.X[0]**2 + grid.X[1]**2)/20))
for _ in range(300):
    psi = so.step(psi)
```

Para um conjunto de geradores novo, `cs.make_propagator(mats)` escolhe sozinho: Clifford se
${S_a,S_b}=2\delta_{ab}$, isoespectral se o espectro de $\hat n\cdot\mathbf S$ não depende de $\hat n$
(detectado numericamente), e diagonalização caso contrário.

## Resultados principais (ver `figures/` e o PDF)

* Propagadores de forma fechada: erro ~1e-14 contra diagonalização e unitários até a precisão de máquina.
  Sem potencial, a evolução é exata para qualquer Δt; com potencial, a ordem é 2.0.
* Zitterbewegung SU(2): uma única frequência (bandas vizinhas, Δm = ±1), amplitude ∝ s. A simulação
  reproduz a fórmula analítica com erro ~1e-14. No α-T₃ surgem duas frequências, com pesos
  sin²2φ e cos²φ·cos2φ; a de 2vk some em α = 1.
* A mesma regra de seleção vale na absorção: + → − é proibida no dice (2e-20) e permitida no α-T₃.
* Klein: o grafeno reproduz a matriz de transferência exata, e o dice mostra super-Klein (T ≈ 1 em todos os ângulos).
  O spin 3/2 não tem super-Klein. A matriz de transferência confirma o split-operator nos quatro modelos e mostra
  que quase metade da onda transmitida vai para a banda lenta (|m| = 1/2).
* Campos de calibre: H = v S·(k + A) = v S·k + v S·A(r); o termo de calibre é local e usa a mesma forma fechada.
  Níveis de Landau reproduzidos (α-T₃: E_n = ±v√(2eB(n + sin²φ)) mais a banda plana), e uma faixa de strain
  funciona como filtro de vale (K refletido, K′ transmitido), em acordo com a matriz de transferência.

## Notas numéricas

* **Campos de calibre em grade periódica**: o fluxo total precisa ser nulo. `gauge.magnetic_disk_A` usa um anel
  compensador; `gauge.landau_strip_A` põe uma faixa compensadora na borda da caixa, longe do pacote.
* **Banda plana e degraus de potencial**: a banda plana local fica em $E=V(\mathbf r)$. Se um ponto da grade
  tiver $V=E$ (p.ex. o truque de "meio peso" $V_0/2$ na borda de uma barreira com $E=V_0/2$), ele vira uma
  impureza ressonante que aprisiona o pacote. Use grade deslocada (`Grid(..., center=dx/2)`), com as
  interfaces entre pontos.
* O passo cinético é exato. O erro de splitting cresce com $\Delta t\,\|[T,V]\|$, e degraus abruptos exigem
  $\Delta t\,k_{max}$ moderado.
* Para H estático, U(k) é calculado uma única vez (cache). A forma fechada compensa mais quando
  H depende do tempo (campos, Floquet), porque aí U é recalculado a cada passo.

## Paper

`paper/main.tex` (REVTeX 4.2, formato PRB em uma coluna) → `paper/main.pdf`: *Closed-form split-operator
propagators for Dirac–Weyl materials with arbitrary pseudospin*, de S. L. N. dos Santos e D. R. da Costa. Bibliografia em `paper/refs.bib` (estilo
`apsrev4-2`). As figuras vêm de `figures/en/` via `\graphicspath`; para submeter ao arXiv ou a uma revista,
copie-as para junto do `.tex` (ou ajuste o caminho). O paper aponta para este repositório,
<https://github.com/levsan13/cliffordsplit>, na seção *Code availability*.

## Como citar

Os metadados de citação estão em [CITATION.cff](CITATION.cff) (botão *Cite this repository* no GitHub) e, para o
arquivamento no Zenodo, em [.zenodo.json](.zenodo.json). Cite também o paper que acompanha o código.

## Licença

MIT, veja [LICENSE](LICENSE).
