"""Étape 11 - Études complémentaires : précocité, sources, nombre de parcelles, bords, confiance.

    python code/11_etudes.py                  toutes les études
    python code/11_etudes.py precocite        une seule

Le modèle étudié est le TempCNN, avec les réglages trouvés à l'étape 9. Le SVM sert de
comparaison pour la précocité et les sources, parce qu'il accepte aussi AlphaEarth.
"""
import json
import sys
import time

import numpy as np
import pandas as pd
import torch

import config as cfg
from evaluation import notes
from jeu import charger, examens
from modeles_dl import Reseau
from modeles_ml import Modele

torch.set_num_threads(1)
GRAINES = (0, 1, 2)
FINS_DE_MOIS = {"octobre": 6, "novembre": 9, "décembre": 12, "janvier": 15, "février": 18,
                "mars": 21, "avril": 24, "mai": 27, "juin": 30}
lire = lambda nom: json.loads((cfg.TABLES / nom).read_text(encoding="utf-8"))
G_CNN = lire("reglages_tempcnn_hiver.json")["TempCNN"]["reglages"]
G_SVM = lire("reglages_ml_hiver.json")["SVM"]["reglages"]


def prevoir(modele, x, j, tours):
    """Entraîne à chaque tour et rend les réponses et les probabilités des parcelles du test."""
    prevu, proba = np.full(len(j.y), "", object), np.full((len(j.y), len(j.classes)), np.nan)
    for a, t in tours:
        m = modele().fit(x[a], j.y[a])
        p = m.predict_proba(x[t])
        prevu[t] = m.noms[p.argmax(1)]
        proba[np.ix_(t, [j.classes.index(c) for c in m.noms])] = p
    return prevu, proba


def noter(lignes, j, prevu, **infos):
    t = prevu != ""
    n = notes(j.y[t], prevu[t].astype(str), j.classes)
    lignes.append(dict(**infos, **n))
    return n["f1_macro"]


def reprise(nom):
    """Les lignes déjà calculées : on peut arrêter et relancer. Pour tout refaire, efface le tableau."""
    f = cfg.TABLES / f"{nom}.csv"
    return pd.read_csv(f).to_dict("records") if f.exists() else []


def precocite():
    lignes = reprise("precocite")
    f_detail = cfg.TABLES / "precocite_previsions.csv"
    detail = [pd.read_csv(f_detail)] if lignes else []
    for mois, fin in FINS_DE_MOIS.items():
        if mois in {l["mois"] for l in lignes}:
            continue
        j = charger("hiver", fin=fin)
        x, ex = j.cube(), examens(j)
        for examen in ("B", "C Tadla", "D bis"):
            for g in GRAINES:
                prevu, _ = prevoir(lambda: Reseau("TempCNN", G_CNN, g), x, j, ex[examen])
                noter(lignes, j, prevu, modele="TempCNN", mois=mois, periodes=fin, examen=examen, graine=g)
                t = prevu != ""
                detail.append(pd.DataFrame(dict(num=j.p.num[t], mois=mois, examen=examen, graine=g, vrai=j.y[t], prevu=prevu[t])))
        print(mois, {e: round(np.mean([l["f1_macro"] for l in lignes if l["mois"] == mois and l["examen"] == e]), 3) for e in ("B", "C Tadla", "D bis")}, flush=True)
        pd.concat(detail).to_csv(f_detail, index=False)
        pd.DataFrame(lignes).to_csv(cfg.TABLES / "precocite.csv", index=False)


def sources():
    j = charger("hiver")
    ex, lignes = examens(j), reprise("sources")
    for nom, s in {"Sentinel-2 seul": ("optique",), "Sentinel-1 seul": ("radar",), "Sentinel-1 et 2": ("optique", "radar")}.items():
        if nom in {l["source"] for l in lignes}:
            continue
        for examen in ("B", "C Tadla", "D bis"):
            for g in GRAINES:
                noter(lignes, j, prevoir(lambda: Reseau("TempCNN", G_CNN, g), j.cube(s), j, ex[examen])[0], modele="TempCNN", source=nom, examen=examen, graine=g)
        print("TempCNN", nom, {e: round(np.mean([l["f1_macro"] for l in lignes if l["source"] == nom and l["examen"] == e]), 3) for e in ("B", "C Tadla", "D bis")}, flush=True)
        pd.DataFrame(lignes).to_csv(cfg.TABLES / "sources.csv", index=False)


def effectif():
    j = charger("hiver")
    x, ex, lignes = j.cube(), examens(j), reprise("effectif_apprentissage")
    for part in (0.03, 0.06, 0.12, 0.25, 0.5, 1.0):
        if part in {l["part"] for l in lignes}:
            continue
        for g in GRAINES:
            rng, tours = np.random.default_rng(g), []
            for a, t in ex["B"]:
                # Tirage dans chaque culture, avec au moins 2 parcelles, pour garder toutes les classes
                k = np.concatenate([rng.permutation(np.flatnonzero(j.y[a] == c))[: max(2, round(part * (j.y[a] == c).sum()))] for c in j.classes])
                tours.append((a[k], t))
            noter(lignes, j, prevoir(lambda: Reseau("TempCNN", G_CNN, g), x, j, tours)[0], part=part,
                  parcelles_apprentissage=int(np.mean([len(a) for a, _ in tours])), graine=g)
        print(part, lignes[-1]["parcelles_apprentissage"], round(np.mean([l["f1_macro"] for l in lignes[-3:]]), 3), flush=True)
        pd.DataFrame(lignes).to_csv(cfg.TABLES / "effectif_apprentissage.csv", index=False)


def bords():
    """Pixels intérieurs seulement, ou parcelle entière ? Et quel effet de la taille ?"""
    lignes, tout = [], []
    for version, nom in (("s2", "intérieur (retrait de 10 m)"), ("s2_entiere", "parcelle entière")):
        j = charger("hiver", version=version)
        x, ex = j.cube(), examens(j)
        for g in GRAINES:
            prevu, _ = prevoir(lambda: Reseau("TempCNN", G_CNN, g), x, j, ex["B"])
            noter(lignes, j, prevu, version=nom, graine=g)
            t = prevu != ""
            tout.append(pd.DataFrame(dict(num=j.p.num[t], ha=j.p.ha[t], version=nom, graine=g, juste=(prevu[t] == j.y[t]))))
        print(nom, round(np.mean([l["f1_macro"] for l in lignes[-3:]]), 3), flush=True)
    pd.DataFrame(lignes).to_csv(cfg.TABLES / "bords.csv", index=False)
    t = pd.concat(tout)
    t["taille"] = pd.cut(t.ha, [0, 0.25, 0.5, 1, 2, 5, 1000], labels=["< 0,25", "0,25 à 0,5", "0,5 à 1", "1 à 2", "2 à 5", "> 5"])
    t.groupby(["version", "taille"], observed=True).agg(parcelles=("num", "nunique"), exactitude=("juste", "mean")).round(4).to_csv(cfg.TABLES / "taille_parcelles.csv")


def blocs():
    """Pourquoi des blocs de 5 km ? On refait l'examen B avec des blocs de 1 à 20 km. Avec un SVM, dix fois plus rapide que le réseau."""
    from sklearn.model_selection import StratifiedGroupKFold
    j = charger("hiver")
    x, c, lignes = j.tableau(), j.p.geometry.centroid, reprise("taille_blocs")
    n = np.arange(len(j.y))
    for km in (0, 1, 2, 5, 10, 20):
        if km in {l["km"] for l in lignes}:
            continue
        groupe = n if km == 0 else (c.x // (1000 * km)).astype(int).astype(str) + "_" + (c.y // (1000 * km)).astype(int).astype(str)
        tours = [(a, t[~j.reglage[t]]) for a, t in StratifiedGroupKFold(5, shuffle=True, random_state=cfg.GRAINE).split(n, j.y, groupe)]
        prevu = np.full(len(j.y), "", object)
        for a, t in tours:
            prevu[t] = Modele("SVM", G_SVM, 0).fit(x[a], j.y[a]).predict(x[t])
        noter(lignes, j, prevu, km=km, blocs=len(np.unique(groupe)))
        print(km, "km", round(lignes[-1]["f1_macro"], 3), flush=True)
        pd.DataFrame(lignes).to_csv(cfg.TABLES / "taille_blocs.csv", index=False)


def confiance():
    """Probabilités moyennes sur trois graines, pour les examens B, C et D : le modèle sait-il quand il se trompe ?"""
    j = charger("hiver")
    x, ex, sortie = j.cube(), examens(j), []
    for examen in ("B", "C Tadla", "D bis"):
        proba = np.mean([prevoir(lambda: Reseau("TempCNN", G_CNN, g), x, j, ex[examen])[1] for g in GRAINES], 0)
        t = ~np.isnan(proba).all(1)
        p = pd.DataFrame(np.nan_to_num(proba[t]), columns=[f"p_{c}" for c in j.classes])
        ordre = np.argsort(-p.to_numpy(), 1)
        p.insert(0, "num", j.p.num[t].to_numpy())
        p.insert(1, "examen", examen)
        p.insert(2, "vrai", j.y[t])
        p.insert(3, "prevu", np.array(j.classes)[ordre[:, 0]])
        p.insert(4, "deuxieme", np.array(j.classes)[ordre[:, 1]])
        p.insert(5, "confiance", np.nan_to_num(proba[t]).max(1))
        sortie.append(p)
        juste = (p.vrai == p.prevu).to_numpy()
        print(examen, "exactitude", juste.mean().round(3), "| confiance moyenne", p.confiance.mean().round(3),
              "| exactitude des 70 % les plus sûres", juste[np.argsort(-p.confiance.to_numpy())[: int(0.7 * len(p))]].mean().round(3), flush=True)
        pd.concat(sortie).round(4).to_csv(cfg.TABLES / "confiance.csv", index=False)


def interpretation():
    """Valeurs SHAP exactes du XGBoost : quelles mesures, à quelles dates, poussent vers chaque culture ?
    Calculées sur des blocs que le modèle n'a pas vus (premier tour de l'examen B)."""
    import xgboost as xgb
    j = charger("hiver")
    x, noms = j.tableau(), j.noms_colonnes()
    a, t = examens(j)["B"][0]
    m = Modele("XGBoost", lire("reglages_ml_hiver.json")["XGBoost"]["reglages"], 0).fit(x[a], j.y[a])
    c = np.abs(m.m.get_booster().predict(xgb.DMatrix(x[t]), pred_contribs=True)[:, :, :-1])  # parcelle x culture x colonne
    lignes = []
    for k, culture in enumerate(m.noms):
        v = c[:, k].mean(0)
        lignes.append(pd.DataFrame(dict(culture=culture, variable=[n.split("|")[0] for n in noms], periode=[n.split("|")[1] for n in noms], importance=v / v.sum())))
    t = pd.concat(lignes)
    t.round(6).to_csv(cfg.TABLES / "shap.csv", index=False)
    print((100 * t.groupby("variable").importance.sum() / len(m.noms)).sort_values(ascending=False).head(10).round(1).to_string())


if __name__ == "__main__":
    etudes = dict(confiance=confiance, sources=sources, bords=bords, effectif=effectif, precocite=precocite, interpretation=interpretation, blocs=blocs)
    for nom in sys.argv[1:] or etudes:
        t0 = time.time()
        print(f"\n=== {nom} ===", flush=True)
        etudes[nom]()
        print(f"{nom} terminée en {time.time() - t0:.0f} s", flush=True)
