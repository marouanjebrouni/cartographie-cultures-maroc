"""Lance toutes les étapes dans l'ordre et écrit ce qu'elles affichent dans « journaux ».

    python code/lancer_tout.py                  tout, depuis le début
    python code/lancer_tout.py --depuis 10      reprend à l'étape 10
    python code/lancer_tout.py --rapide         garde les modèles déjà entraînés (compter 30 minutes au lieu d'une journée)

Quelques étapes se font à la main, parce qu'elles ont besoin d'un compte Google ou de QGIS : le script vérifie
seulement que leurs fichiers sont là, et dit quoi faire s'ils manquent.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
BRUT = RACINE / "donnees" / "brutes" / "satellite"
ENV = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}  # sinon Windows écrit mal les accents dans les journaux
SERIES = RACINE / "donnees" / "traitees" / "series.npz"
LOURD = True  # étape longue, sautée par --rapide

ETAPES = [  # numéro, commande, longue ?, fichier dont l'étape a besoin et consigne s'il manque
    (1, "code/01_verite_terrain.py", False, None),
    (2, "code/02_nettoyage.py", False, None),
    (3, "code/03_essai_pilote.py", False, None),
    (4, "code/04_preparer_earth_engine.py", False, None),
    (6, "code/06_assembler_series.py", False, (BRUT / "earth_engine", "Étape 5, à la main : lance code/earth_engine/extraction.js dans Earth Engine, puis range les 22 CSV dans donnees/brutes/satellite/earth_engine")),
    (7, "code/07_controle_ndvi.py", False, None),
    (8, "code/08_machine_learning.py", LOURD, None),
    (9, "code/09_deep_learning.py", LOURD, None),
    (10, "code/10_comparer.py", False, None),
    (11, "code/11_etudes.py", LOURD, None),
    (12, "code/12_ameliorations.py", LOURD, None),
    (13, "code/13_modele_final.py", LOURD, None),
    (14, "code/14_erreurs.py", False, None),
    (15, "code/15_carte_tadla.py", LOURD, (BRUT / "tadla", "À la main : lance segmentation_tadla.js puis extraction_tadla.js dans Earth Engine, et range les fichiers dans donnees/brutes/satellite/tadla")),
    (17, "code/17_figures_methode.py", False, None),
    (18, "code/18_figures_resultats.py", False, None),
    (19, "code/19_controle_photo.py", False, (RACINE / "captures" / "controle_carte", "À la main : python code/19_controle_photo.py tirage, puis qgis/photos_carte.py dans QGIS, puis remplis controle_photo_lecture.csv")),
    (20, "tests/verifier.py", False, None),
]


def main():
    o = argparse.ArgumentParser()
    o.add_argument("--depuis", type=int, default=1)
    o.add_argument("--rapide", action="store_true")
    o = o.parse_args()
    (RACINE / "journaux").mkdir(exist_ok=True)
    for numero, script, longue, besoin in ETAPES:
        if numero < o.depuis:
            continue
        if longue and o.rapide:
            print(f"{numero:>2}  {script:<36} gardée (option --rapide)")
            continue
        if numero == 6 and SERIES.exists() and not (BRUT / "earth_engine").exists():
            print(f"{numero:>2}  {script:<36} gardée (les séries sont déjà dans le dépôt)")
            continue
        if besoin and not (besoin[0].exists() and any(besoin[0].iterdir())):
            sys.exit(f"\nIl manque des fichiers.\n{besoin[1]}\nPuis relance : python code/lancer_tout.py --depuis {numero}")
        t0 = time.time()
        print(f"{numero:>2}  {script:<36} ", end="", flush=True)
        journal = RACINE / "journaux" / (Path(script).stem + ".txt")
        with open(journal, "w", encoding="utf-8") as f:
            r = subprocess.run([sys.executable, "-W", "ignore", script], cwd=RACINE, stdout=f, stderr=subprocess.STDOUT, env=ENV)
        print(f"{time.time() - t0:6.0f} s", "" if r.returncode == 0 else "ERREUR")
        if r.returncode:
            sys.exit(f"\nDernières lignes de {journal.name} :\n" + "\n".join(journal.read_text(encoding="utf-8").splitlines()[-12:]) + f"\n\nCorrige, puis relance : python code/lancer_tout.py --depuis {numero}")
    print("\nTout est refait. Les tableaux et les figures sont dans « resultats ».")


if __name__ == "__main__":
    main()
