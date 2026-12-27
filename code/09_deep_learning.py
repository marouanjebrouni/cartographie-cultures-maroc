"""Étape 9 - Régler puis examiner les réseaux de neurones, avec les mêmes examens que l'étape 8.

    python code/09_deep_learning.py                      les trois réseaux, les deux saisons
    python code/09_deep_learning.py hiver TempCNN        un seul réseau, une seule saison

On peut arrêter et relancer sans rien perdre. Pour tout recalculer, efface les fichiers scores_*, previsions_* et reglages_* du réseau.
"""
import json
import sys
import time

import numpy as np
import optuna
import pandas as pd
import torch
from sklearn.metrics import f1_score

import config as cfg
from evaluation import notes
from jeu import charger, examens
from modeles_dl import RESEAUX, Reseau, proposer

ESSAIS = 25
GRAINES = (0, 1, 2)
optuna.logging.set_verbosity(optuna.logging.WARNING)


def regler(j, nom, x):
    """Même règle que pour le machine learning : campagne 2024 hors Tadla, note sur les blocs de réglage."""
    a = np.flatnonzero(~j.reglage & (j.p.campagne == 2024).to_numpy() & (j.p.region != "Tadla").to_numpy())
    t = np.flatnonzero(j.reglage)

    def note(essai):
        return f1_score(j.y[t], Reseau(nom, proposer(essai, nom)).fit(x[a], j.y[a]).predict(x[t]), average="macro")

    etude = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=cfg.GRAINE))
    etude.optimize(note, n_trials=ESSAIS)
    return etude.best_params, etude.best_value


if __name__ == "__main__":
    saisons = [a for a in sys.argv[1:] if a in ("hiver", "ete")] or ["hiver", "ete"]
    noms = [a for a in sys.argv[1:] if a in RESEAUX] or list(RESEAUX)
    torch.set_num_threads(1)  # aussi rapide pour un petit réseau, et le résultat ne dépend plus du nombre de cœurs
    for saison in saisons:
        j = charger(saison)
        x = j.cube()
        for nom in noms:
            fichier = f"{nom.lower()}_{saison}"
            t0, scores, previsions = time.time(), [], []
            f_regl, f_scores = cfg.TABLES / f"reglages_{fichier}.json", cfg.TABLES / f"scores_{fichier}.csv"
            if f_regl.exists() and f_scores.exists():  # reprise : les examens déjà notés ne sont pas refaits
                g, v = json.loads(f_regl.read_text(encoding="utf-8"))[nom].values()
                scores, previsions = pd.read_csv(f_scores).to_dict("records"), [pd.read_csv(cfg.TABLES / f"previsions_{fichier}.csv")]
            else:
                g, v = regler(j, nom, x)
            (cfg.TABLES / f"reglages_{fichier}.json").write_text(json.dumps({nom: dict(reglages=g, f1_reglage=v)}, indent=2), encoding="utf-8")
            print(f"{saison} {nom} réglé en {time.time() - t0:.0f} s : {v:.3f} {g}", flush=True)
            for examen, tours in examens(j, saison).items():
                if examen in {s["examen"] for s in scores}:
                    continue
                for graine in GRAINES:
                    prevu = np.full(len(j.y), "", object)
                    for a, t in tours:
                        prevu[t] = Reseau(nom, g, graine).fit(x[a], j.y[a]).predict(x[t])
                    t = np.flatnonzero(prevu != "")
                    scores.append(dict(modele=nom, examen=examen, graine=graine, **notes(j.y[t], prevu[t].astype(str), j.classes)))
                    previsions.append(pd.DataFrame(dict(num=j.p.num.to_numpy()[t], modele=nom, examen=examen, graine=graine,
                                                        vrai=j.y[t], prevu=prevu[t])))
                pd.DataFrame(scores).to_csv(cfg.TABLES / f"scores_{fichier}.csv", index=False)
                pd.concat(previsions).to_csv(cfg.TABLES / f"previsions_{fichier}.csv", index=False)
                print(f"   {examen:<11} F1 macro {np.mean([s['f1_macro'] for s in scores[-3:]]):.3f}   exactitude {np.mean([s['exactitude'] for s in scores[-3:]]):.3f}   {time.time() - t0:.0f} s", flush=True)
