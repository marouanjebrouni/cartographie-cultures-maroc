"""Étape 3 - Essai pilote avec les séries Sentinel-2 2024 fournies par les auteurs.

But : savoir en deux minutes si les cultures se séparent, avant de lancer la grande
extraction. Ces séries commencent en janvier : l'automne manque, le radar aussi.
"""
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold

import config as cfg
from outils import lire_gpkg

PAS, QUINZAINES = 15, 12  # douze quinzaines, de janvier à juin
BANDES = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
PRINCIPALES = ["Blé", "Luzerne", "Betterave", "Maïs", "Olivier", "Agrumes", "Pomme de terre"]


def series_regulieres():
    """Médiane par quinzaine, puis interpolation des quinzaines sans image claire."""
    z = np.load(cfg.VERITE / "s2_auteurs_2024.npz")
    noms = list(z["noms"])
    b = z["bandes"][:, [noms.index(n) for n in BANDES]].astype("float32") / 1e4
    clair = (z["ndvi"] > -0.2) & (b[:, 0] < 0.25) & (z["jour"] < 360)  # bleu > 0,25 : nuage
    t = pd.DataFrame(b[clair], columns=BANDES)
    t["parcelle"], t["quinzaine"] = z["code"][clair], z["jour"][clair] // PAS
    m = t.groupby(["parcelle", "quinzaine"]).median()
    x = np.full((len(z["parcel_id"]), 360 // PAS, len(BANDES)), np.nan, "float32")
    x[m.index.get_level_values(0), m.index.get_level_values(1)] = m.values
    temps = np.arange(x.shape[1])
    for serie in x:
        vu = ~np.isnan(serie[:, 0])
        for k in range(len(BANDES)):
            serie[:, k] = np.interp(temps, temps[vu], serie[vu, k])
    return x, {i: k for k, i in enumerate(z["parcel_id"].astype(str))}


def indices(x):
    b = {n: x[:, :, k] for k, n in enumerate(BANDES)}
    rap = lambda u, v: (u - v) / (u + v + 1e-6)
    evi = 2.5 * (b["B8"] - b["B4"]) / (b["B8"] + 6 * b["B4"] - 7.5 * b["B2"] + 1)
    return np.stack([rap(b["B8"], b["B4"]), evi, rap(b["B3"], b["B8"]), rap(b["B8A"], b["B11"]),
                     rap(b["B8A"], b["B5"]), rap(b["B11"], b["B12"])], -1)


def foret():
    return RandomForestClassifier(400, class_weight="balanced_subsample", min_samples_leaf=2, n_jobs=-1, random_state=0)


def validation(x, y, groupes):
    """Cinq tours. Les parcelles d'un même groupe restent toujours du même côté."""
    prevu = np.empty(len(y), object)
    for a, t in StratifiedGroupKFold(5, shuffle=True, random_state=cfg.GRAINE).split(x, y, groupes):
        prevu[t] = foret().fit(x[a], y[a]).predict(x[t])
    return prevu


if __name__ == "__main__":
    serie, rang = series_regulieres()
    x = np.concatenate([serie, indices(serie)], -1)[:, :QUINZAINES]
    p = lire_gpkg(cfg.TRAITE / "parcelles.gpkg")
    p = p[(p.campagne == 2024) & p.region.isin(["Doukkala", "Tadla", "Haouz"]) & (p.categorie != "Association") & p.id.isin(rang)]
    y = np.where(p.culture.isin(PRINCIPALES), p.culture,
                 np.where(p.culture.isin(["Sol nu", "Adventices"]), "Non cultivé", "Autres"))
    x = x[p.id.map(rang)].reshape(len(p), -1)
    centre = p.geometry.centroid
    bloc = (centre.x // 5000).astype(int).astype(str) + "_" + (centre.y // 5000).astype(int).astype(str)

    prevus = {"A. Parcelles au hasard": (y, validation(x, y, p.champ.values)),
              "B. Blocs de 5 km": (y, validation(x, y, bloc.values))}
    ici = (p.region == "Tadla").values
    prevus["C. Tadla jamais vue"] = (y[ici], foret().fit(x[~ici], y[~ici]).predict(x[ici]))

    scores = []
    for test, (vrai, prevu) in prevus.items():
        # Une classe présente dans moins de 30 parcelles du test n'a pas de score fiable
        classes = [c for c, n in pd.Series(vrai).value_counts().items() if n >= 30]
        scores.append(dict(test=test, parcelles=len(vrai), classes_comptees=len(classes), exactitude=accuracy_score(vrai, prevu),
                           f1_macro=f1_score(vrai, prevu, labels=classes, average="macro")))
        pd.DataFrame(classification_report(vrai, prevu, output_dict=True, zero_division=0)).T.to_csv(
            cfg.TABLES / f"pilote_rapport_{test[0]}.csv")
        noms = sorted(set(y))
        pd.DataFrame(confusion_matrix(vrai, prevu, labels=noms), noms, noms).to_csv(cfg.TABLES / f"pilote_confusion_{test[0]}.csv")
    s = pd.DataFrame(scores).round(3)
    s.to_csv(cfg.TABLES / "pilote_scores.csv", index=False)
    print(s.to_string(index=False))
