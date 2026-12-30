"""Configuração comum dos exemplos: caminhos, estilo de figura, utilitários."""
import json
import os
import sys
import time

try:  # console do Windows (cp1252) não imprime sobrescritos/acentos de forma confiável
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
# Idioma das figuras: CLIFFORD_LANG=en grava figuras em inglês (para o paper) em figures/en e
# os dados correspondentes em results/en, sem tocar nas versões em português.
LANG = os.environ.get("CLIFFORD_LANG", "pt").lower()
RES_PT = os.path.join(ROOT, "results")          # dados de referência (lidos por outros scripts)
FIG = os.path.join(ROOT, "figures") if LANG == "pt" else os.path.join(ROOT, "figures", LANG)
RES = RES_PT if LANG == "pt" else os.path.join(ROOT, "results", LANG)
os.makedirs(FIG, exist_ok=True)
os.makedirs(RES, exist_ok=True)

# traduções PT -> EN aplicadas a todos os textos da figura no modo inglês (frases longas primeiro)
_EN = [
    ("onda plana (analítico)", "plane wave (analytic)"),
    ("amplitude da ZB", "ZB amplitude"),
    ("ângulo de incidência", "angle of incidence"),
    ("banda plana (0)", "flat band (0)"), ("banda inferior (−)", "lower band (−)"), ("1ª ordem", "1st order"),
    ("proibida", "forbidden"), ("(só cúbica)", "(cubic only)"), ("população final", "final population"),
    ("Transmissão por barreira retangular", "Transmission through a rectangular barrier"),
    ("matriz de transferência", "transfer matrix"), ("ângulo de incidência", "angle of incidence"),
    ("tracejado", "dashed"), ("banda rápida", "fast branch"), ("banda lenta", "slow branch"),
    ("probabilidade", "probability"),
    ("largura", "width"), ("exato, média sobre o pacote", "exact, packet average"),
    ("Espectro de", "Spectrum of"), ("num disco de campo uniforme", "in a uniform-field disk"),
    ("linhas pontilhadas: níveis de Landau exatos", "dotted lines: exact Landau levels"),
    ("unidades de", "units of"), ("faixa pseudo-magnética", "pseudo-magnetic stripe"),
    ("faixa de campo pseudo-magnético (strain) filtra o vale", "strain pseudo-magnetic stripe filters the valley"),
    ("alpha-T3, alpha=0.5", r"$\alpha$-T$_3$, $\alpha$=0.5"),
    ("Grafeno", "Graphene"), ("grafeno", "graphene"), ("bicamada", "bilayer"), ("biquadrática", "biquadratic"),
    ("cúbica", "cubic"), ("ordem medida", "measured order"), ("transmissão", "transmission"), ("Barreira", "Barrier"),
    ("barreira", "barrier"), ("(graus)", "(deg)"), ("vale ", "valley "), (" em ", " at "),
    ("diagonalização", "diagonalization"), ("forma fechada", "closed form"), ("tempo para montar", "time to build"),
    ("numa grade", "on a grid"), ("pacote após", "packet after"),
]


def L(text):
    """Traduz um texto de figura no modo inglês (identidade no modo português)."""
    if LANG != "en":
        return text
    for pt, en in _EN:
        text = text.replace(pt, en)
    return text

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "legend.fontsize": 8.5,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "lines.linewidth": 1.6,
})

# Figuras do paper: desenhadas no tamanho em que são impressas (REVTeX em duas colunas). Com letras de 8 pt, as
# maiúsculas e os números saem com 2 mm de altura, o mínimo que a APS pede. Uso: plt.rcParams.update(PAPER).
COLUNA, PAGINA = 3.4, 6.2       # larguras em polegadas: uma coluna e as duas (0,88 da largura do texto)
PAPER = {"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
         "legend.fontsize": 8, "legend.frameon": False, "legend.handlelength": 1.6, "legend.columnspacing": 1.2,
         "lines.linewidth": 1.1, "axes.linewidth": 0.6, "grid.linewidth": 0.5, "xtick.major.width": 0.6,
         "ytick.major.width": 0.6, "savefig.dpi": 600, "savefig.bbox": "standard",
         "figure.constrained_layout.use": True, "figure.constrained_layout.h_pad": 0.02,
         "figure.constrained_layout.w_pad": 0.02}

# paleta categórica (ordem fixa por pseudospin). As cores de grafeno, alpha-T3, dice e spin 3/2 se distinguem
# entre si também em caso de daltonismo.
C = {
    "s12": "#2a6fdb",   # pseudospin 1/2 (grafeno)
    "s1": "#d9480f",    # pseudospin 1 (dice)
    "s32": "#228b52",   # pseudospin 3/2
    "s2": "#7048e8",    # pseudospin 2
    "at3": "#a0148c",   # alpha-T3 intermediário
    "ref": "#212529",   # referência / analítico
    "grey": "#868e96",
}


def savefig(fig, name):
    if LANG == "en":
        from matplotlib.text import Text
        for t in fig.findobj(Text):
            s = t.get_text()
            if s:
                t.set_text(L(s))
    path = os.path.join(FIG, name)
    fig.savefig(path)
    plt.close(fig)
    print("figura:", os.path.relpath(path, ROOT))


def save_json(obj, name):
    path = os.path.join(RES, name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    print("dados:", os.path.relpath(path, ROOT))


def maquina():
    """Processador, versões e número de threads, gravados junto das medidas de tempo."""
    import platform

    import numpy
    cpu = platform.processor()
    if sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    elif os.path.exists("/proc/cpuinfo"):
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            cpu = next((ln.split(":", 1)[1].strip() for ln in f if ln.startswith("model name")), cpu)
    return dict(cpu=cpu, python=platform.python_version(), numpy=numpy.__version__,
                threads=int(os.environ.get("OMP_NUM_THREADS", 0)) or None)


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.dt = time.perf_counter() - self.t0
