"""Étape 8 - Régler puis examiner les modèles de machine learning.

1. Réglage avec Optuna, le même nombre d'essais pour tous, sur les blocs mis de côté.
2. Examens A, B, C et D, avec trois graines aléatoires pour les modèles qui tirent au sort.

Un modèle déjà calculé n'est pas refait : on peut arrêter et relancer sans rien perdre.
Pour tout recalculer, efface les fichiers scores_ml_*, previsions_ml_* et reglages_ml_*.
"""
import json
import time

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import f1_score

import config as cfg
from evaluation import notes
from jeu import charger, examens
from modeles_ml import ENTREES, Modele, entree, proposer

ESSAIS = 25
GRAINES = (0, 1, 2)
ALEATOIRES = {"Forêt aléatoire", "XGBoost"}
optuna.logging.set_verbosity(optuna.logging.WARNING)


def regler(j, nom, x):
    """On apprend sur la campagne 2024 hors Tadla, on note sur les blocs de réglage."""
    a = np.flatnonzero(~j.reglage & (j.p.campagne == 2024).to_numpy() & (j.p.region != "Tadla").to_numpy())
    t = np.flatnonzero(j.reglage)
    if ENTREES[nom] == "ndvi":
        return {}, np.nan

    def note(essai):
        return f1_score(j.y[t], Modele(nom, proposer(essai, nom)).fit(x[a], j.y[a]).predict(x[t]), average="macro")

    etude = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=cfg.GRAINE))
    etude.optimize(note, n_trials=ESSAIS)
    return etude.best_params, etude.best_value


if __name__ == "__main__":
    for saison in ("hiver", "ete"):
        j = charger(saison)
        print(f"\n=== {saison} : {len(j.y)} parcelles, {j.reglage.sum()} pour le réglage ===", flush=True)
        f_scores, f_prev, f_regl = (cfg.TABLES / f"{n}_ml_{saison}.{e}" for n, e in (("scores", "csv"), ("previsions", "csv"), ("reglages", "json")))
        reprise = all(f.exists() for f in (f_scores, f_prev, f_regl))
        reglages = json.loads(f_regl.read_text(encoding="utf-8")) if reprise else {}
        scores = pd.read_csv(f_scores).to_dict("records") if reprise else []
        previsions = [pd.read_csv(f_prev)] if reprise else []
        for nom in ENTREES:
            if nom in reglages:
                continue
            t0 = time.time()
            x = entree(j, nom)
            g, v = regler(j, nom, x)
            reglages[nom] = dict(reglages=g, f1_reglage=v)
            for examen, tours in examens(j, saison).items():
                for graine in GRAINES if nom in ALEATOIRES else (0,):
                    prevu = np.full(len(j.y), "", object)
                    for a, t in tours:
                        prevu[t] = Modele(nom, g, graine).fit(x[a], j.y[a]).predict(x[t])
                    t = np.flatnonzero(prevu != "")
                    scores.append(dict(modele=nom, examen=examen, graine=graine, **notes(j.y[t], prevu[t].astype(str), j.classes)))
                    previsions.append(pd.DataFrame(dict(num=j.p.num.to_numpy()[t], modele=nom, examen=examen, graine=graine,
                                                        vrai=j.y[t], prevu=prevu[t])))
            s = pd.DataFrame(scores)
            s = s[s.modele == nom].groupby("examen").f1_macro.mean().round(3)
            print(f"{nom:<26} réglage {v:.3f} | " + " | ".join(f"{e} {s[e]:.3f}" for e in s.index) + f" | {time.time() - t0:.0f} s", flush=True)
            pd.DataFrame(scores).to_csv(f_scores, index=False)
            pd.concat(previsions).to_csv(f_prev, index=False)
            f_regl.write_text(json.dumps(reglages, indent=2, ensure_ascii=False), encoding="utf-8")
