"""Étape 10 - Réunir toutes les notes, calculer les intervalles de confiance et comparer les modèles.

Aucun modèle n'est réentraîné ici : on relit les prévisions écrites par les étapes 8 et 9.
"""
import glob

import numpy as np
import pandas as pd

import config as cfg
from evaluation import intervalle, mcnemar, par_classe
from jeu import SAISONS, charger


def etaler(g):
    """Une ligne par parcelle, une colonne par graine."""
    return g.drop_duplicates("num").set_index("num").vrai, g.pivot(index="num", columns="graine", values="prevu")


if __name__ == "__main__":
    for saison in ("hiver", "ete"):
        lire = lambda quoi: pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(cfg.TABLES / f"{quoi}_*_{saison}.csv")))], ignore_index=True)
        notes, prev = lire("scores"), lire("previsions")
        blocs = charger(saison).p.set_index("num").bloc
        classes = SAISONS[saison]["classes"]

        resume = notes.groupby(["modele", "examen"]).agg(
            parcelles=("parcelles", "first"), classes_notees=("classes_notees", "first"), exactitude=("exactitude", "mean"),
            f1_macro=("f1_macro", "mean"), ecart_graines=("f1_macro", "std")).reset_index()
        bornes, detail, reponses = [], [], {}
        for (modele, examen), g in prev.groupby(["modele", "examen"]):
            vrai, p = etaler(g)
            reponses[modele, examen] = p[0].astype(str)  # première graine : une réponse contre une réponse, sans avantage pour les réseaux
            y, p = vrai.loc[p.index].to_numpy(str), p.to_numpy(str)
            bornes.append(dict(modele=modele, examen=examen, **intervalle(y, p, blocs.loc[reponses[modele, examen].index].to_numpy(str), classes)))
            detail.append(par_classe(y, p, classes).assign(modele=modele, examen=examen))
        resume = resume.merge(pd.DataFrame(bornes), on=["modele", "examen"]).sort_values(["examen", "f1_macro"], ascending=[True, False])
        resume.round(4).to_csv(cfg.TABLES / f"comparaison_{saison}.csv", index=False)
        pd.concat(detail).round(4).to_csv(cfg.TABLES / f"notes_par_culture_{saison}.csv", index=False)

        tests = []
        vrais = prev.drop_duplicates("num").set_index("num").vrai.astype(str)
        for examen, g in resume.groupby("examen"):
            premier = g.iloc[0].modele
            for autre in g.modele.iloc[1:]:
                a = reponses[premier, examen]
                b = reponses[autre, examen].loc[a.index]
                tests.append(dict(examen=examen, meilleur=premier, autre=autre, **mcnemar(vrais.loc[a.index].to_numpy(), a.to_numpy(), b.to_numpy())))
        t = pd.DataFrame(tests)
        # Correction de Holm : on fait plusieurs comparaisons, il faut être plus exigeant
        t["p_corrigee"] = t.groupby("examen").p_valeur.transform(
            lambda s: pd.Series(np.minimum(1, np.maximum.accumulate(np.sort(s) * np.arange(len(s), 0, -1))), index=s.sort_values().index))
        t.to_csv(cfg.TABLES / f"mcnemar_{saison}.csv", index=False)

        print(f"\n=== {saison} : F1 macro moyen ===")
        print(resume.pivot(index="modele", columns="examen", values="f1_macro").round(3)
              .sort_values("B", ascending=False).to_string())
