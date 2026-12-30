"""
Reproduz todas as figuras e dados (figures/, results/) usados nas notas e no paper.

    cd examples
    python run_all.py            # todos (cerca de 1 h num notebook)
    python run_all.py 02 07      # só alguns

Os exemplos 03_klein_1d e 06 são os mais demorados (~20 min cada).
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = [
    "00_inicio_rapido.py",
    "01_validacao_propagadores.py",
    "02_zitterbewegung.py",
    "03_klein_1d.py",
    "03_klein_borda.py",                  # usa results/03_klein_1d.json
    "03_klein_2d.py",
    "04_convergencia_split.py",
    "05_campo_dependente_tempo.py",
    "06_campos_de_calibre.py",
    "07_klein_matriz_transferencia.py",   # usa results/03_klein_1d.json
]

if __name__ == "__main__":
    wanted = sys.argv[1:]
    for script in SCRIPTS:
        if wanted and not any(script.startswith(w) for w in wanted):
            continue
        t0 = time.time()
        print(f"==> {script}", flush=True)
        log = os.path.join(HERE, "..", "results", f"log_{script[:-3]}.txt")
        with open(log, "w", encoding="utf-8") as f:
            r = subprocess.run([sys.executable, script], cwd=HERE, stdout=f, stderr=subprocess.STDOUT)
        print(f"    {'ok' if r.returncode == 0 else 'FALHOU'} em {time.time() - t0:.0f} s  (log: {os.path.relpath(log, HERE)})",
              flush=True)
        if r.returncode != 0:
            sys.exit(r.returncode)
