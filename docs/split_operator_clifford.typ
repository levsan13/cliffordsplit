// Documento teórico do projeto — compilar a partir de D:\Clifford com:
//   typst compile --root . docs/split_operator_clifford.typ docs/split_operator_clifford.pdf

#set document(title: "Split-operator generalizado para Hamiltonianos de Dirac–Weyl de pseudospin arbitrário")
#set page(paper: "a4", margin: (x: 2.2cm, y: 2.3cm), numbering: "1")
#set text(font: "New Computer Modern", size: 10.5pt, lang: "pt")
#set par(justify: true, leading: 0.62em)
#set heading(numbering: "1.")
#set math.equation(numbering: "(1)")
#show heading.where(level: 1): it => block(above: 1.4em, below: 0.8em, text(size: 12.5pt, it))
#show heading.where(level: 2): it => block(above: 1.1em, below: 0.6em, text(size: 11pt, it))
#show figure.caption: set text(size: 9pt)
#show figure.caption: set par(justify: false)
#show link: set text(fill: rgb("#1f5fbf"))

// ---------- utilidades
#let vS = $bold(S)$
#let vw = $bold(w)$
#let vk = $bold(k)$
#let nh = $hat(bold(n))$
#let ket(x) = $lr(|#x chevron.r)$
#let bra(x) = $lr(chevron.l #x|)$
#let sinc = $op("sinc")$
#let tr = $op("tr")$
// com up: true arredonda para cima; use nas frases que dão um limite ("no máximo", "abaixo de")
#let sci(x, d: 1, up: false) = {
  if x == 0 { $0$ } else {
    let e = calc.floor(calc.log(calc.abs(x), base: 10))
    let m = x / calc.pow(10.0, e)
    m = if up { calc.ceil(m * calc.pow(10, d) - 1e-9) / calc.pow(10, d) } else { calc.round(m, digits: d) }
    if calc.abs(m) >= 10 { m = m / 10; e = e + 1 }
    $#m times 10^(#e)$
  }
}
#let fx(x, d: 4) = str(calc.round(x, digits: d))

// ---------- dados numéricos (gerados pelos scripts em examples/)
#let val = json("../results/01_validacao.json")
#let zb = json("../results/02_zitterbewegung.json")
#let kl = json("../results/03_klein_1d.json")
#let k2 = json("../results/03_klein_2d.json")
#let kb = json("../results/03_klein_borda.json")
#let cv = json("../results/04_convergencia.json")
#let td = json("../results/05_campo_dependente_tempo.json")
#let gj = json("../results/06_campos_de_calibre.json")
#let tmj = json("../results/07_klein_matriz_transferencia.json")

#align(center)[
  #text(size: 16pt, weight: "bold")[Split-operator generalizado para Hamiltonianos \ de Dirac–Weyl de pseudospin arbitrário]
  #v(0.3em)
  #text(size: 11pt)[De Clifford (pseudospin 1/2) a DKP (spin 1), spin 3/2 e SU(4)]
  #v(0.4em)
  #text(size: 11pt)[S. L. N. dos Santos]
  #v(0.1em)
  #text(size: 9.5pt, style: "italic")[Departamento de Física, Universidade Federal do Ceará, Campus do Pici, 60455-900 Fortaleza, Ceará, Brasil]
  #v(0.2em)
  #text(size: 9.5pt, fill: luma(90))[Projeto `cliffordsplit` — notas teóricas e resultados numéricos]
]

#v(0.6em)
#block(fill: luma(244), inset: 10pt, radius: 3pt, width: 100%)[
  *Resumo.* Para $H(vk) = epsilon_0(vk) I + vS dot.op vw(vk)$, o passo cinético do split-operator exige
  $U(vk) = exp(-i Delta t H(vk) \/ planck)$ em cada ponto da grade de momentos. No grafeno, a relação de
  Clifford ${S_a, S_b} = 2 delta_(a b)$ dá a fórmula de Euler $U = cos w - i (sin w \/ w) vS dot.op vw$.
  Mostramos que a propriedade que realmente importa é mais fraca: o espectro de $vS dot.op nh$ não depender
  da direção $nh$. Então $nh dot.op vS$ satisfaz uma *identidade polinomial* $product_j (nh dot.op vS - lambda_j) = 0$,
  cuja forma polarizada generaliza a álgebra de Clifford (grau 2) para a álgebra de Duffin–Kemmer–Petiau
  (grau 3, spin 1), para spin 3/2 (grau 4) e para spin $s$ qualquer (grau $2s+1$). Pela fórmula de Sylvester,
  $U$ é um polinômio de grau $2s$ em $vS dot.op nh$ com coeficientes $e^(-i lambda_j |vw| tau)$. Para
  pseudospin SU(2), $U$ é a matriz de rotação de Wigner e pode ser construída como a potência simétrica
  $"Sym"^(2s)$ do rotor de Clifford $2 times 2$ do grafeno. Tratamos também o caso SU(4): Clifford $4 times 4$
  (BHZ, Luttinger via quadrupolos) e não-Clifford (bicamada, fórmula biquadrática). Tudo está implementado e
  validado (erro $tilde 10^(-14)$ contra diagonalização, convergência $cal(O)(Delta t^2)$). A estrutura
  algébrica tem consequências físicas diretas: regras de seleção na Zitterbewegung e na absorção, e
  tunelamento super-Klein. Campos de calibre (magnético e de strain) entram como um termo local exponenciado
  pela mesma forma fechada; reproduzimos níveis de Landau e um filtro de vale. Uma matriz de transferência
  para pseudospin arbitrário confirma o super-Klein do dice e mostra que o spin 3/2 não o tem.
]

= Formulação do problema

Materiais 2D cujo Hamiltoniano de baixa energia é do tipo Dirac–Weyl escrevem-se como
$
  H(vk) = epsilon_0(vk) I_N + sum_(a=1)^n w_a (vk) S_a equiv epsilon_0 I + vS dot.op vw(vk),
$ <eq:H>
com $vS = (S_1, dots, S_n)$ matrizes Hermitianas $N times N$ fixas e $vw(vk) in RR^n$ um campo no espaço
de momentos. No grafeno, $vS = (sigma_x, sigma_y)$ e $vw = planck v_F (xi k_x, k_y)$; uma massa entra como
$w_3 sigma_z$. Na presença de um potencial $V(bold(r))$, o método split-operator
@feit1982 @chaves2010 com a fatoração simétrica de Strang @strang1968 propaga
$
  psi(t + Delta t) = e^(-i V Delta t \/ 2 planck) cal(F)^(-1) [U(vk) thin cal(F) [e^(-i V Delta t \/ 2 planck) psi(t)]] + cal(O)(Delta t^3),
  quad U(vk) = e^(-i Delta t H(vk) \/ planck).
$ <eq:split>
O custo e a precisão do método dependem de calcularmos $U(vk)$ em forma fechada em cada um dos
$tilde 10^5$–$10^6$ pontos da grade. Escrevendo $tau = Delta t \/ planck$ e $theta = |vw| tau$, para o grafeno vale
$
  U = e^(-i epsilon_0 tau) [cos theta thin I - i (sin theta) / (|vw|) thin vS dot.op vw].
$ <eq:euler>
A pergunta deste projeto é: *o que generaliza a @eq:euler para pseudospin 1, 3/2, ... e para SU(4)?*

= Por que a fórmula do grafeno funciona: álgebra de Clifford

Se ${S_a, S_b} = 2 delta_(a b) I$, então
$(vS dot.op vw)^2 = 1/2 sum_(a b) w_a w_b {S_a, S_b} = |vw|^2 I$, e a série de $exp$ separa-se em potências
pares ($prop I$) e ímpares ($prop vS dot.op vw$), dando a @eq:euler. Geometricamente, na álgebra do espaço
físico $"Cl"_(3,0)$ o operador $B = i nh dot.op bold(sigma)$ é um bivetor unitário (o dual do vetor $nh$), com $B^2 = -1$, e
$U = exp(-B theta)$ é um _rotor_: o passo de tempo gira o pseudospin de $2 theta$ em torno de $vw(vk)$
@vaz2016 @dargys2013 @vrbik1994 @wheeler2003.

*Representações.* $"Cl"(n)$ tem representação irredutível de dimensão $2^(floor(n\/2))$, construída por
produtos tensoriais de Pauli (Brauer–Weyl / Jordan–Wigner, @toppan2002):
$Gamma_(2j-1) = Z^(times.o (j-1)) times.o X times.o I dots$,
$Gamma_(2j) = Z^(times.o (j-1)) times.o Y times.o I dots$ e, para $n$ ímpar,
$Gamma_(2m+1) = Z^(times.o m)$. Em $4 times 4$ cabem cinco matrizes $Gamma_a$ anticomutantes (as de
$"SO"(5) subset "SU"(4)$). Os 15 geradores de $"su"(4)$ são os $Gamma_a$ mais os dez
$Gamma_(a b) = [Gamma_a, Gamma_b] \/ 2i$. Todo Hamiltoniano $H = epsilon_0 + bold(d)(vk) dot.op bold(Gamma)$ é de
Clifford e usa a @eq:euler com $vw -> bold(d)$. Exemplos: o modelo BHZ @bhz2006, Dirac $4 times 4$ com
massas, e o grafeno com spin e vale quando todos os termos anticomutam. Seu espectro tem só dois níveis,
$epsilon_0 plus.minus |bold(d)|$, ambos duplamente degenerados. Termos em $Gamma_(a b)$ quebram a estrutura.

*Spin 3/2 quadrático é Clifford.* Com as matrizes de spin-3/2, os cinco quadrupolos
$Gamma_1 = {S_y, S_z}\/sqrt(3)$, $Gamma_2 = {S_z, S_x}\/sqrt(3)$, $Gamma_3 = {S_x, S_y}\/sqrt(3)$,
$Gamma_4 = (S_x^2 - S_y^2)\/sqrt(3)$ e $Gamma_5 = S_z^2 - 5\/4$ anticomutam @murakami2004, e
$
  (vk dot.op vS)^2 = 5/4 k^2 I + bold(d)(vk) dot.op bold(Gamma), quad |bold(d)| = k^2.
$
Logo o Hamiltoniano de Luttinger $(gamma_1 + 5 gamma_2 \/ 2) k^2 - 2 gamma_2 (vk dot.op vS)^2 = gamma_1 k^2 - 2 gamma_2 bold(d) dot.op bold(Gamma)$
é de Clifford e tem propagador dado pela @eq:euler (verificado em `tests/test_core.py`). Já o
Hamiltoniano _linear_ $vk dot.op vS$ de spin 3/2 (Rarita–Schwinger–Weyl) não é, como veremos.

= Pseudospin $s >= 1$: as matrizes de spin não formam álgebra de Clifford

As matrizes de spin-$s$ satisfazem a álgebra de Lie $[S_i, S_j] = i epsilon_(i j k) S_k$, mas os
anticomutadores não são escalares para $s >= 1$. Para spin 1,
${S_x, S_y} = mat(0, 0, -i; 0, 0, 0; i, 0, 0) != 0$ e $(nh dot.op vS)^2 = I - ket(0_nh) bra(0_nh)$ é um
projetor, não a identidade. A @eq:euler falha. O que sobrevive é a *covariância rotacional*:
$nh dot.op vS = R thin S_z thin R^dagger$, de modo que o espectro de $nh dot.op vS$ é sempre ${-s, dots, s}$.

== Identidade polinomial: a generalização da relação de Clifford

Chamamos um conjunto de geradores de *isoespectral* se o espectro de $X equiv nh dot.op vS$ não depende do
versor $nh$, com autovalores distintos $lambda_1, dots, lambda_d$. Então
$
  P(X) = product_(j=1)^d (X - lambda_j) = 0 quad forall nh
  quad <=> quad
  product_(j=1)^d (vS dot.op vw - lambda_j |vw|) = 0 quad forall vw in RR^n.
$ <eq:poly>
Para espectro simétrico só aparecem potências pares de $|vw|$, e a @eq:poly é uma identidade polinomial
em $vw$. Igualando os coeficientes dos monômios $w_a w_b dots$ (polarização) obtemos as relações da
álgebra. Indicando por $(a b c dots)$ a simetrização normalizada sobre os índices:

#align(center, table(
  columns: 4, align: (left, center, left, left), stroke: 0.4pt + luma(170), inset: 5pt,
  table.header([*caso*], [*espectro de* $nh dot.op vS$], [*identidade*], [*forma polarizada*]),
  [pseudospin 1/2 (grafeno, $Gamma$'s)], [$plus.minus 1$], [$X^2 = 1$], [$S_(\(a) S_(b\)) = delta_(a b)$ (Clifford)],
  [spin 1, $alpha$-T#sub[3], Lieb], [$0, plus.minus 1$], [$X^3 = X$], [$S_(\(a) S_b S_(c\)) = delta_(\(a b) S_(c\))$],
  [spin 3/2], [$plus.minus 1/2, plus.minus 3/2$], [$X^4 = 5/2 X^2 - 9/16$], [$S_(\(a) S_b S_c S_(d\)) = 5/2 delta_(\(a b) S_c S_(d\)) - 9/16 delta_(\(a b) delta_(c d\))$],
  [spin $s$], [$-s, dots, s$], [$product_m (X - m) = 0$], [grau $2s+1$],
))

Para grau 3 existe uma álgebra clássica mais forte: a de *Duffin–Kemmer–Petiau* (DKP) @duffin1938 @kemmer1939,
$
  beta_a beta_b beta_c + beta_c beta_b beta_a = delta_(a b) beta_c + delta_(b c) beta_a ,
$ <eq:dkp>
que implica a identidade cúbica. As matrizes de spin 1 a satisfazem. Na base cartesiana
$(S_i)_(j k) = -i epsilon_(i j k)$ vale $(S_i S_j)_(a b) = delta_(i j) delta_(a b) - delta_(i b) delta_(j a)$, e daí
segue a @eq:dkp diretamente. O Hamiltoniano linearizado da rede de Lieb @shen2010 também a satisfaz. O modelo
$alpha$-T#sub[3] @raoux2014 é o contraexemplo instrutivo. Para $0 < alpha < 1$, as matrizes
$S_x (alpha), S_y (alpha)$ *não* fecham SU(2) e *não* satisfazem DKP (com $tan phi = alpha$, o maior elemento do
resíduo é $2 cos phi cos 2 phi$, ou seja, $1.07$ em $alpha = 0.5$), mas satisfazem a identidade cúbica simetrizada até $10^(-15)$. A estrutura mínima que garante uma forma
fechada é, portanto, a identidade polinomial @eq:poly, e não a álgebra de Lie nem a DKP completa.

*Observação sobre "álgebras de Clifford de formas cúbicas".* A literatura matemática (p.ex. @wang2019) define
a álgebra de Clifford de uma forma $f$ de grau $m$ por $(sum_i a_i x_i)^m = f(a)$, com lado direito escalar.
Para matrizes Hermitianas e $m >= 3$ isso força todos os autovalores a terem o mesmo módulo, o que leva de volta a
$X^2 prop I$. A versão Hermitiana fisicamente relevante mantém potências inferiores, como
$(vS dot.op vw)^3 = |vw|^2 (vS dot.op vw)$: o espectro é ${0, plus.minus |vw|}$ e a banda plana aparece
naturalmente.

== Fórmula de Sylvester: o propagador para qualquer identidade polinomial

Se $P(X) = 0$ com raízes simples $lambda_j$, os polinômios de Lagrange
$Pi_j (X) = product_(l != j) (X - lambda_l) \/ (lambda_j - lambda_l)$ são os projetores espectrais
($Pi_j Pi_l = delta_(j l) Pi_j$, $sum_j Pi_j = I$), ou seja, os *projetores de banda*. Então
$
  U = e^(-i epsilon_0 tau) sum_(j=1)^d e^(-i lambda_j theta) thin Pi_j (X)
    = e^(-i epsilon_0 tau) sum_(p=0)^(d-1) c_p (theta) X^p,
  quad c_p (theta) = sum_j C_(j p) e^(-i lambda_j theta),
$ <eq:sylvester>
onde $C_(j p)$ (coeficiente de $X^p$ em $Pi_j$) é uma matriz *constante*, calculada uma vez só. Para
espectro simétrico, agrupando $plus.minus mu$:
$
  U = Q_0 + sum_(mu > 0) Q_mu (X^2) [cos(mu theta) - i (sin(mu theta)) / mu X],
  quad Q_mu = product_(nu != mu, thin nu >= 0) (X^2 - nu^2) / (mu^2 - nu^2),
$ <eq:par-impar>
com $Q_0$ presente só quando $0$ é autovalor (spin inteiro, banda plana). Casos explícitos:

- *Clifford* ($lambda = plus.minus 1$): $U = cos theta - i sin theta X$, que é a @eq:euler.
- *Cúbico* (spin 1, dice, Lieb, $alpha$-T#sub[3] para todo $alpha$; $lambda = 0, plus.minus 1$):
  $
    U = I - i sin theta thin X + (cos theta - 1) X^2 .
  $ <eq:cubic>
- *Spin 3/2* ($lambda = plus.minus 1/2, plus.minus 3/2$):
  $
    U = (9\/4 - X^2)/2 [cos theta/2 - 2i sin theta/2 thin X] + (X^2 - 1\/4)/2 [cos (3 theta)/2 - (2i)/3 sin (3theta)/2 thin X].
  $ <eq:s32>
- *Spin 2*: $Q_0 = (X^2 - 1)(X^2 - 4)\/4$, $Q_1 = -X^2 (X^2 - 4)\/3$, $Q_2 = X^2 (X^2 - 1)\/12$, e
  $U = Q_0 + Q_1 [cos theta - i sin theta X] + Q_2 [cos 2 theta - i/2 sin 2 theta X]$.

O custo é de $d - 2$ produtos matriciais por ponto $vk$. Não há singularidade em $vw = 0$, pois ali
$c_p (0) = delta_(p 0)$.

= SU(2): o propagador é uma rotação gerada pelo rotor de Clifford

Para pseudospin SU(2), $U = e^(-i theta nh dot.op vS)$ é a matriz de Wigner $D^((s))(R(nh, theta))$: em cada
$vk$ o pseudospin *precessiona* em torno de $vw(vk)$ com frequência angular $|vw(vk)| \/ planck$. Como a
representação de spin $s$ é a potência simétrica $"Sym"^(2s)(CC^2)$, basta conhecer o rotor $2 times 2$ do
grafeno (Clifford), com metade do ângulo:
$
  u = cos theta/2 thin I - i sin theta/2 thin nh dot.op bold(sigma) = mat(a, b; c, d).
$
Com bósons de Schwinger @schwinger1952 ($n_1 = s + m$, $n_2 = s - m$) obtém-se
$
  D_(n'_1, n_1) = sum_(p + q = n'_1) binom(n_1, p) binom(n_2, q) a^p c^(n_1 - p) b^q d^(n_2 - q)
  sqrt(((n'_1)! thin (n'_2)!) / ((n_1)! thin (n_2)!)) .
$ <eq:sym>
Esta é a resposta mais direta à pergunta "como generalizar usando a álgebra de Clifford": *o propagador
de qualquer material de pseudospin $s$ é a $2s$-ésima potência simétrica do propagador de Clifford do
grafeno*. Fisicamente, um férmion de Dirac–Weyl de spin $s$ comporta-se como uma coleção de
pseudospins 1/2 com velocidades diferentes (a "multirrefringência" de @lan2011; ver também @dora2011). A
@eq:sym evita a matriz de Vandermonde da @eq:sylvester, cujo condicionamento piora para $s$ grande, e é a
mais rápida para $s >= 3\/2$ (@tab:custo). Fórmulas polinomiais compactas equivalentes estão em
@curtright2014.

= Além do isoespectral: SU(4) não-Clifford (bicamada de grafeno)

Na bicamada (empilhamento Bernal, @mccann2013) $H(vk)$ é $4 times 4$ com espectro
${plus.minus E_1(vk), plus.minus E_2(vk)}$. A razão $E_1 \/ E_2$ depende de $vk$, então os geradores não são
isoespectrais. Mesmo assim, ponto a ponto vale $H^4 - (E_1^2 + E_2^2) H^2 + E_1^2 E_2^2 = 0$, e os níveis
saem só de traços: $E_1^2 + E_2^2 = tr H^2 \/ 2$ e $E_1^4 + E_2^4 = tr H^4 \/ 2$. Com as funções inteiras
$A(x) = cos(tau sqrt(x))$ e $B(x) = sin(tau sqrt(x)) \/ sqrt(x)$ de $x = E^2$:
$
  U = A(x_2) - i B(x_2) H + (H^2 - x_2) [A[x_1, x_2] - i B[x_1, x_2] H],
$ <eq:biq>
$
  A[x_1, x_2] = (A(x_1) - A(x_2)) / (x_1 - x_2) = -tau^2/2 sinc(tau (E_1 + E_2)/2) sinc(tau (E_1 - E_2)/2),
$
onde $A[x_1, x_2]$ é a diferença dividida, escrita de forma estável com $sinc x = sin x \/ x$. Em geral, pelo teorema de
Cayley–Hamilton, $U$ é sempre um polinômio de grau $<= N - 1$ em $H$, com coeficientes dados por diferenças
divididas de $e^(-i tau lambda)$ nos autovalores. A forma fechada existe sempre que os autovalores são
conhecidos analiticamente; caso contrário, a diagonalização em lote é a referência. Para $H$ estático ela
custa pouco, porque $U(vk)$ é calculado uma única vez.

= O algoritmo e sua validação

A implementação (`cliffordsplit`, Python/NumPy) separa três ingredientes: (i) os *geradores* e a verificação
das identidades (`algebras.py`); (ii) os *propagadores* `CliffordPropagator` (@eq:euler),
`IsospectralPropagator` (@eq:sylvester, que detecta o espectro sozinho), `SpinRotationPropagator`
(@eq:sym), `BiquadraticPropagator` e `EighPropagator` (referência); (iii) o *split-operator* @eq:split,
com potenciais escalares, matriciais e dependentes do tempo. Um potencial matricial
$V(bold(r)) = v_0(bold(r)) + bold(m)(bold(r)) dot.op bold(M)$ (massa $Delta(bold(r)) sigma_z$, troca, etc.) é
exponenciado no espaço real *com a mesma forma fechada*. Para $H$ ou $V$ dependentes do tempo usa-se o
ponto médio $t + Delta t\/2$, e a ordem 2 se mantém.

Propriedades: (a) $U$ é unitário até a precisão de máquina; (b) sem potencial o método é *exato* para
qualquer $Delta t$; (c) com potencial o erro global é $cal(O)(Delta t^2)$.

#figure(
  {
    set text(size: 8.5pt)
    table(
      columns: 7, align: (left, center, center, center, right, right, right), stroke: 0.4pt + luma(170), inset: 4pt,
      table.header([*material / método*], [$N$], [*erro vs eigh*], [*desvio unitário*], [*fechada (ms)*], [*eigh (ms)*], [*ganho*]),
      ..val.casos.map(r => (
        r.material, str(r.N), sci(r.erro_max), sci(r.unitariedade),
        str(calc.round(1000 * r.t_forma_fechada)), str(calc.round(1000 * r.t_eigh)),
        str(calc.round(r.aceleracao, digits: 1)) + "×",
      )).flatten()
    )
  },
  caption: [Precisão e custo para montar $U(vk)$ numa grade $#val.grade.at(0) times #val.grade.at(1)$ com
  $Delta t = #val.dt$, com NumPy, uma thread e processador #val.maquina.cpu.replace(regex("^\d+th Gen |\((?:R|TM)\)"), "")
  (`examples/01_validacao_propagadores.py`). O ganho importa sobretudo quando $U$ precisa
  ser recalculado a cada passo (campos dependentes do tempo, @sec:pulso).],
) <tab:custo>

#figure(
  image("../figures/04_convergencia.png", width: 62%),
  caption: [Erro em $t = T$ para espalhamento por um potencial gaussiano: ordem
  #fx(cv.values().map(r => r.inclinacao).sum() / cv.len(), d: 3) (média dos cinco casos) para Clifford $2 times 2$,
  cúbico, $"Sym"^3$, Clifford $4 times 4$ e biquadrático. Sem potencial (símbolos vazios), o erro fica em
  $tilde 10^(-14)$ para qualquer $Delta t$.],
) <fig:conv>

= Consequências físicas da estrutura algébrica

== Zitterbewegung: uma única frequência para SU(2)

Para $H = g v thin vS dot.op vk$ com $vS$ de spin $s$, a equação de Heisenberg dá
$dot(vS) = g v thin vk times vS$: o valor esperado $chevron.l vS chevron.r_vk$ precessiona como um vetor
clássico. Isso só é possível porque $vS$ fecha SU(2). Com velocidade $bold(v) = g v vS$ e um pacote com spinor
coerente $ket(S_z = s)$, momento médio $k_0 hat(x)$ e amplitude $phi(vk)$:
$
  chevron.l y chevron.r (t) - y_0 = -s sum_vk |phi(vk)|^2 k_x / k^2 [1 - cos(g v k t)] .
$ <eq:zb>
A ZB tem *uma única frequência*, o espaçamento entre bandas vizinhas, e amplitude proporcional a $s$ (para o grafeno, $s = 1\/2$, isso recupera os resultados de @maksimova2008).
Mais geralmente, $bold(v)$ é um operador vetorial: pelo teorema de Wigner–Eckart só há interferência entre
bandas com $Delta m = plus.minus 1$, onde $m$ é o autovalor de $hat(vk) dot.op vS$, mesmo para spinores que não são
estados coerentes. Para grafeno, $g = 2$ ($bold(sigma) = 2 vS$).

#figure(
  image("../figures/02a_zb_spin_s.png", width: 66%),
  caption: [$chevron.l y chevron.r (t)$ para pseudospin 1/2, 1, 3/2 e 2, com pacote de largura $sigma = 8$, $k_0 = 2$
  e spinor $ket(S_z = s)$ (linhas: split-operator; círculos: @eq:zb). Diferença máxima:
  #sci(calc.max(..zb.A.values().map(r => r.max_erro))). Partindo de
  $ket(S_z = 1\/2)$ ou de um spinor aleatório no spin 3/2, as amplitudes em $2k_0$ e $3k_0$ ficam abaixo de
  #sci(calc.max(..zb.C.map(r => calc.max(calc.abs(r.A_2k), calc.abs(r.A_3k)))), up: true), contra $tilde 0.5$ em $k_0$.],
) <fig:zb>

*$alpha$-T#sub[3]: a assinatura da álgebra cúbica não-SU(2).* Para $k_0 hat(x)$ e spinor inicial
$(1, 0, 0)$, os elementos de matriz $bra(+) S_y ket(-) = i cos 2 phi$ e
$bra(+) S_y ket(0) = i sqrt(2) sin phi cos phi$ ($tan phi = alpha$) dão, no limite de onda plana,
$
  chevron.l v_y chevron.r (t) \/ v = -sin^2 2 phi thin sin(v k_0 t) - cos^2 phi thin cos 2 phi thin sin(2 v k_0 t).
$ <eq:at3>
A componente em $2 v k_0$ (transição $+ <-> -$, com $Delta m = 2$ na linguagem SU(2)) *se anula exatamente
em $alpha = 1$*, onde a álgebra fecha SU(2).

#figure(
  image("../figures/02b_zb_alpha_t3.png", width: 95%),
  caption: [Esquerda: $chevron.l v_y chevron.r (t)$ no $alpha$-T#sub[3] (linhas: split-operator; pontos:
  @eq:at3). Direita: amplitudes ajustadas (símbolos) contra $sin^2 2phi$ e $cos^2 phi cos 2 phi$ (linhas). Os desvios
  (no máximo #(calc.ceil(1000 * calc.max(..zb.B.map(r => calc.max(calc.abs(r.A_k - r.pred_k), calc.abs(r.A_2k - r.pred_2k))))) / 1000))
  vêm da largura finita do pacote.],
) <fig:at3>

== Absorção de um pulso: a mesma regra de seleção <sec:pulso>

Com acoplamento mínimo $vk -> vk + bold(A)(t)$ e $bold(A) = A_0 sin^2(pi t \/ T_p) sin(Omega t) hat(y)$,
$U(vk, t)$ precisa ser recalculado a cada passo. É aqui que a forma fechada mais paga: na grade
$128 times 128$ e com uma thread, #fx(td.grade_2d.at("forma fechada (Sylvester)").por_passo_ms, d: 1) ms/passo, contra
#fx(td.grade_2d.at("diagonalização (eigh)").por_passo_ms, d: 1) ms/passo com diagonalização, e populações
finais idênticas. A perturbação é linear em $vS$, e os elementos de matriz são os mesmos da ZB. Em
$alpha = 1$ a transição $+ -> -$ em $Omega = 2 v k_0$ dá
#sci(td.resultados.at("1.0").P_menos.at(td.Omega.position(o => calc.abs(o - 2.0) < 0.011)), d: 0)
(proibida), contra #sci(td.resultados.at("0.5").P_menos.at(td.Omega.position(o => calc.abs(o - 2.0) < 0.011)), d: 2)
em $alpha = 0.5$, de acordo com a 1ª ordem. Ressonâncias de dois fótons via banda plana ($+ -> 0 -> -$ em
$Omega = v k_0$, $tilde 10^(-4)$) aparecem nos dois casos. Compare com @mojarro2020. Para pseudospin geral, as
transições entre bandas só ligam níveis vizinhos @dora2011.

#figure(
  image("../figures/05_pulso_alpha_t3.png", width: 95%),
  caption: [População final após o pulso ($A_0 = #td.A0$, $T_p = #td.Tp$) em função de $Omega$. Linhas
  pontilhadas: teoria de perturbação de 1ª ordem com $|bra(0) S_y ket(+)|^2 = sin^2 2phi \/ 2$ e
  $|bra(-) S_y ket(+)|^2 = cos^2 2 phi$.],
) <fig:pulso>

== Tunelamento de Klein e super-Klein <sec:klein>

Como a barreira $V_0 thin Theta(x) Theta(D - x)$ é uniforme em $y$, $k_y$ se conserva, e o problema se reduz a
uma série de problemas 1D, um para cada ângulo de incidência $gamma$. Em $E = V_0 \/ 2$, o grafeno tem a transmissão
angular conhecida @katsnelson2006, enquanto o pseudospin 1 (rede dice, @malcolm2016) tem *super-Klein*, $T = 1$ para
qualquer ângulo @shen2010 @urban2011.
#let gexact = kl.resultados.at("grafeno (s=1/2)")
#let dice = kl.resultados.at("dice (s=1)")
Para o grafeno, o split-operator (extrapolado em $d x$) difere da matriz de transferência exata, calculada
como média sobre o pacote, por no máximo #sci(calc.max(..gexact.map(r => calc.abs(r.T - r.T_exato_pacote))), up: true).
Para o dice, $T >= #fx(calc.min(..dice.map(r => r.T)), d: 4)$ em todos os ângulos; o desvio de 1 vem da
largura em energia do pacote. A curva do $alpha$-T#sub[3] com $alpha = 0.5$ fica entre a do grafeno e a do dice em todos os
ângulos, de acordo com @illes2017.
#let rsw = kl.resultados.at("spin-3/2 (RSW)")
O Weyl linear de spin 3/2 *não* tem super-Klein: $T = #fx(rsw.at(3).T, d: 3)$ em 30° e
$T = #fx(rsw.at(7).T, d: 3)$ em 70° (médias sobre o pacote). Parte da onda transmitida sai na banda lenta (@fig:klein2d). A
@sec:tm confirma esse resultado com uma matriz de transferência exata e explica sua origem.

#let borda(k) = kb.resultados.at(k).filter(r => calc.abs(r.angulo - 30) < 1e-6).first()
#let bd = borda("dice (s=1)")
#let bg = borda("grafeno (s=1/2)")
*Lição numérica (e física) da banda plana.* A banda plana local fica em $E = V(bold(r))$. Se algum ponto da
grade tem $V = E$, como no truque de "meio peso" $V_0 \/ 2$ na borda da barreira, ele age como uma camada de
espessura $d x$ com a banda plana na energia do pacote, uma impureza ressonante. A 30° e com $d x = #kb.dx$, isso
derruba a transmissão do dice de 1 para #fx(bd.T_meio_peso, d: 2), e #calc.round(100 * bd.preso)% da probabilidade ainda está
presa na barreira no fim da simulação. Pela matriz de transferência com as duas camadas, o valor depois de um
tempo longo é #fx(bd.T_tm_meio_peso, d: 2). No grafeno, sem banda plana, o mesmo truque só muda $T$ de
#fx(bg.T_deslocada, d: 3) para #fx(bg.T_meio_peso, d: 3) (`examples/03_klein_borda.py`). A solução é uma grade
deslocada, com as interfaces entre pontos. Em barreiras
suaves, onde $V(x)$ passa continuamente por $E$, o acoplamento à banda plana é físico e deve ser levado em
conta.

#figure(
  image("../figures/03a_klein_transmissao.png", width: 70%),
  caption: [Transmissão em $E = V_0\/2$ ($V_0 = #kl.V0$, $D = #kl.D$) para grafeno, $alpha$-T#sub[3]
  ($alpha = 0.5$), dice e spin 3/2 (Rarita–Schwinger–Weyl, $H = 2/3 vk dot.op vS$). Pontos extrapolados
  em $d x$ (Richardson); a @fig:tm sobrepõe a matriz de transferência.],
) <fig:klein>

#figure(
  image("../figures/03b_klein_2d.png", width: 97%),
  caption: [Densidade $|psi|^2$ de pacotes 2D com $E = V_0\/2$, incidindo a 30° sobre a barreira (faixa clara).
  A escala de cor satura em 60% do máximo inicial para $t > 0$. Transmissão:
  #k2.map(r => r.material + " " + fx(r.T, d: 2)).join(", "). No spin 3/2 a onda transmitida se divide
  num pacote rápido (banda $m = 3\/2$, velocidade $v$) e num lento (banda $m = 1\/2$, velocidade $v\/3$):
  é a "multirrefringência" de @lan2011 vista diretamente na dinâmica. Grade mais grossa ($d x = 0.5$) e
  espalhamento angular do pacote tornam estes valores qualitativos; os quantitativos estão na @fig:klein.],
) <fig:klein2d>

= Matriz de transferência para pseudospin arbitrário <sec:tm>

Para perfis constantes por partes em $x$ (barreiras, poços, faixas de campo fatiadas) e $k_y$ conservado,
$H = v [S_x (-i partial_x) + S_y q_y] + V$, com $q_y = k_y + xi A_y$ o momento transversal cinético. Integrando
$H psi = E psi$ através de um degrau, o lado direito é limitado, logo
$
  S_x psi quad "é contínuo".
$ <eq:bc>
Esta é a forma compacta das condições de contorno deduzidas do mesmo modo para a rede dice @urban2011 e para
pseudospin geral @lan2011 @dora2011. Aqui ela vale para qualquer conjunto de geradores, inclusive o $alpha$-T#sub[3].
Para spin semi-inteiro $S_x$ é inversível e o spinor inteiro é contínuo. Para spin inteiro, $alpha$-T#sub[3] e
Lieb, $S_x$ tem núcleo: só a projeção na imagem de $S_x$ é contínua (no dice, $psi_B$ e $psi_A + psi_C$), e as
componentes no núcleo são fixadas algebricamente. Na base em que $S_x = U "diag"(s) U^dagger$, separando
imagem ($r$) e núcleo ($n$) e escrevendo $cal(K) = U^dagger (E - V - v q_y S_y) U$:
$
  chi_n = -cal(K)_(n n)^(-1) cal(K)_(n r) chi_r, quad
  (cal(K)_(r r) - cal(K)_(r n) cal(K)_(n n)^(-1) cal(K)_(n r)) chi_r = k thin v s_r thin chi_r .
$ <eq:tm-modes>
Há $"rank"(S_x)$ modos $k_x$ por região (2 para grafeno e dice, 4 para spin 3/2), com fluxo
$J = v chi_r^dagger "diag"(s_r) chi_r$. A matriz $cal(K)_(n n)$ só é singular em $E = V$, quando a energia
coincide com a banda plana local: é a mesma singularidade por trás da armadilha numérica da @sec:klein. Os
modos são classificados como "para a direita" (propagantes com $J > 0$ ou evanescentes com $"Im" k > 0$) ou
"para a esquerda", e a continuidade de $chi_r$ em cada interface dá um sistema linear para as amplitudes.
Para estabilidade, cada modo evanescente é referenciado na borda da camada onde é menor. O módulo
`transfer.py` faz isso para qualquer conjunto de geradores e qualquer número de camadas.

*Validação.* (i) No grafeno, reproduz a solução $2 times 2$ explícita, e $T + R = 1$ em todos os casos testados, os dois
até $10^(-12)$. (ii) No dice, $T = 1$ em $E = V_0 \/ 2$ para qualquer ângulo e
largura (até $10^(-12)$): o super-Klein @shen2010 @urban2011 sai diretamente da @eq:bc. (iii) Contra o split-operator
(com média sobre o pacote), o desvio máximo é
#tmj.A.pairs().map(((k, r)) => [#k: #sci(r.desvio_max, up: true)]).join([; ]).
Os dois métodos são independentes: um integra a equação dependente do tempo numa grade, o outro resolve o
problema estacionário com a condição de contorno @eq:bc.

#let i30 = tmj.C.angulo.position(a => calc.abs(a - 30) < 1e-6)
#let s32D = tmj.D.at("spin-3/2 (RSW)")
*Por que o spin 3/2 não tem super-Klein.* Com dois canais por energia, a onda incidente na banda rápida
($|m| = 3\/2$) também é convertida, em cada interface, no canal lento ($|m| = 1\/2$, com $|k|$ três vezes
maior). Para uma onda plana com $E = V_0 \/ 2$ a 30°, a barreira transmite #fx(tmj.C.T_rapido.at(i30), d: 3) pela banda rápida e
#fx(tmj.C.T_lento.at(i30), d: 3) pela banda lenta, e reflete #fx(tmj.C.R_rapido.at(i30) + tmj.C.R_lento.at(i30), d: 3)
(@fig:canais). A banda lenta leva, então,
#calc.round(100 * tmj.C.T_lento.at(i30) / (tmj.C.T_rapido.at(i30) + tmj.C.T_lento.at(i30)))% do fluxo transmitido. Essa parcela é
nula na incidência normal e muda bastante com o ângulo e com a largura. A transmissão resolvida por banda já
aparece em @lan2011, com incidência na banda lenta. As fases $q_"rápido" D$ e $q_"lento" D$ são incomensuráveis, então $T(D)$ oscila de forma quase
periódica entre #fx(calc.min(..s32D), d: 3) e 1, enquanto no dice $T(D) = 1$ exatamente. A conversão para a
banda lenta é a componente lenta vista na @fig:klein2d. Os mapas $T(gamma, E)$ da @fig:mapas mostram que a
linha $E = V_0 \/ 2$ é especial só para o pseudospin 1.

#figure(
  image("../figures/07a_klein_tm_vs_split.png", width: 66%),
  caption: [Transmissão em $E = V_0\/2$ ($V_0 = #kl.V0$, $D = #kl.D$). Linhas: matriz de transferência (onda plana).
  Círculos: split-operator da @fig:klein.],
) <fig:tm>

#figure(
  image("../figures/07b_mapas_transmissao.png", width: 66%),
  caption: [$T(gamma, E\/V_0)$ para uma barreira retangular ($V_0 = 2$, $D = 8$). Tracejado: $E = V_0\/2$. A faixa branca em $E = V_0$ é a
  energia da banda plana no interior da barreira (singular para spin inteiro e excluída dos quatro mapas).],
) <fig:mapas>

#figure(
  image("../figures/07c_spin32_canais.png", width: 95%),
  caption: [Esquerda: spin 3/2 em $E = V_0\/2$, transmissão e reflexão por canal (banda rápida: $|m| = 3\/2$;
  banda lenta: $|m| = 1\/2$). Direita: $T$ em função da
  largura da barreira, a 30°.],
) <fig:canais>

= Campos de calibre: campo magnético e strain <sec:gauge>

Para Hamiltonianos lineares em $vk$, o acoplamento mínimo separa-se em dois termos,
$
  H = v vS dot.op (vk + e bold(A)(bold(r))) = underbrace(v vS dot.op vk, "espaço" k) + underbrace(v e thin vS dot.op bold(A)(bold(r)), "espaço real, local"),
$ <eq:gauge>
e o segundo tem a forma $bold(m)(bold(r)) dot.op vS$: é exponenciado no espaço real com a *mesma* forma
fechada (Clifford, cúbica, Sylvester ou $"Sym"^(2s)$). Não aparecem os termos $bold(p) dot.op bold(A)$ e $A^2$
que complicam o split-operator de Schrödinger. O campo pseudo-magnético de strain entra do mesmo jeito, com
$bold(A) -> xi bold(A)_s$, de sinal oposto nos vales $K$ e $K'$ @chaves2010. Na grade periódica o fluxo total
precisa ser nulo. Por isso `gauge.py` constrói um disco de campo uniforme com anel compensador ($bold(A) = 0$
fora dele) e faixas no calibre de Landau com uma faixa compensadora longe da região de interesse.

*Níveis de Landau.* Com $bold(pi) = vk + e bold(A)$, vale $[pi_x, pi_y] = -i e B$ ($planck = 1$), e para
$B > 0$ podemos escrever $pi_- = sqrt(2 e B) thin a$ e $pi_+ = sqrt(2 e B) thin a^dagger$. Para o
$alpha$-T#sub[3], o ansatz $psi = (c_1 ket(n-1), c_0 ket(n), c_(-1) ket(n+1))$ dá
$
  E_n = plus.minus v sqrt(2 e B (n + sin^2 phi)), quad n = 0, 1, 2, dots, quad "além da banda plana" E = 0,
$ <eq:ll>
que interpola entre o grafeno, $sqrt(2 e B n)$, e o dice, $sqrt(e B (2n + 1))$ (conferido com a diagonalização
no espaço de Fock). Para spin $s$ qualquer, $H = v sqrt(e B \/ 2) (S_+ a + S_- a^dagger)$ conserva
$a^dagger a + S_z$ e se fatora em blocos de dimensão $<= 2s + 1$; a função `landau_levels` faz isso
numericamente. A @fig:ll mostra o espectro da autocorrelação $chevron.l psi(0)|psi(t) chevron.r$ de um pacote
dentro do disco magnético: os picos caem sobre os níveis exatos nos quatro materiais, com desvio máximo
#sci(calc.max(..gj.A.casos.values().map(r => r.desvio_max)), up: true), compatível com a resolução espectral
$2 pi \/ T approx 0.016$.

#let gB = gj.B.resultados.values().flatten()
*Filtro de vale por strain.* Uma faixa de largura $W$ com campo pseudo-magnético $B_s$ desloca o momento
transversal cinético de $xi Phi$ ($Phi = B_s W$) entre a entrada e a saída. Como $k_y$ se conserva, a onda só
atravessa se $|E sin gamma \/ v + xi Phi| <= E \/ v$. Para $Phi = E \/ (2v)$, o vale $K$ é refletido para
$gamma > 30°$ e o $K'$ para $gamma < -30°$. Com campo magnético *real* ($bold(A)$ igual nos dois vales) não há
contraste de vale. Na @fig:vale, o split-operator 1D e a matriz de transferência (faixa fatiada em 100
camadas, @sec:tm) diferem no máximo por
#sci(calc.max(..gB.filter(r => calc.abs(calc.abs(r.angulo) - 30) > 1).map(r => calc.abs(r.T_split - r.T_tm_pacote))), up: true)
longe do limiar cinemático. No limiar ($gamma = plus.minus 30°$) a diferença chega a
#sci(calc.max(..gB.map(r => calc.abs(r.T_split - r.T_tm_pacote)))), porque as componentes quase rasantes convergem
devagar numa simulação de tempo finito.
A @fig:vale2d mostra o mesmo efeito num pacote 2D: a 40°, a fração transmitida é #fx(gj.C.K, d: 3) no vale
$K$ e #fx(gj.C.Kp, d: 3) no vale $K'$.

#figure(
  image("../figures/06a_niveis_landau.png", width: 66%),
  caption: [Espectro de $chevron.l psi(0)|psi(t) chevron.r$ (campo $B = #gj.A.B$ num disco de raio 40, $T = 400$).
  Linhas pontilhadas: níveis de Landau exatos. O pico em $E = 0$ no dice e no $alpha$-T#sub[3] é a banda plana,
  que sobrevive ao campo.],
) <fig:ll>

#figure(
  image("../figures/06b_filtro_vale.png", width: 62%),
  caption: [Transmissão por uma faixa de campo pseudo-magnético ($Phi = #gj.B.Phi$, $W = #gj.B.W$) nos vales
  $K$ e $K'$. Linhas: matriz de transferência; símbolos: split-operator. Faixas sombreadas: ângulos em que só
  um vale atravessa.],
) <fig:vale>

#figure(
  image("../figures/06c_filtro_vale_2d.png", width: 62%),
  caption: [Grafeno, pacotes incidindo a 40° na faixa de strain (faixa clara): o vale $K$ é refletido e o
  $K'$ atravessa. Quadros em $t = 180$.],
) <fig:vale2d>

= Perspectivas

- *Strain realista*: somar ao campo pseudo-magnético o potencial de deformação escalar e a renormalização
  anisotrópica da velocidade (ambos locais), e campos uniformes em toda a amostra (fluxo quantizado no toro).
- *Klein e filtros em spin 3/2 e $alpha$-T#sub[3]*: a matriz de transferência permite varrer energia, largura
  e ângulo rapidamente para desenhar filtros de canal (rápido/lento) e de vale.
- *Curvatura de Berry e momento orbital* das bandas de spin $s$ massivas: os projetores da @eq:sylvester
  dão as bandas analiticamente, o que serve para preparar pacotes de banda única e para dinâmica
  semiclássica versus quântica (efeitos Hall de vale/Magnus).
- *Férmions multifold 3D* (CoSi, RhSi; spin 1 e 3/2, @bradlyn2016): a grade e os propagadores já funcionam
  em 3D.
- *Floquet e GPU*: com $U(vk, t)$ em forma fechada, um passo custa só operações elemento a elemento e FFTs,
  e o código NumPy migra diretamente para CuPy.

#bibliography("refs.yml", title: "Referências", style: "american-physics-society")
