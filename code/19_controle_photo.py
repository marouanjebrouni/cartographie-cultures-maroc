"""Étape 19 - Contrôler la carte loin des routes, avec la photo aérienne.

    python code/19_controle_photo.py tirage    tire 160 parcelles de la carte au hasard, sans dire la culture annoncée
    python code/19_controle_photo.py bilan     compare ma lecture des photos à la carte

Les parcelles relevées suivent les routes. Ici, le tirage couvre toute la carte. Sur une photo, on ne reconnaît pas un blé d'une
betterave, mais on voit très bien s'il y a des arbres : c'est donc la seule question posée.
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import binom

import config as cfg
from outils import lire_gpkg

EFFECTIFS = {"Olivier": 45, "Non cultivé": 35, "Agrumes": 20, "Blé": 20, "Autres": 20, "Luzerne": 10, "Betterave": 10}
VERGERS = ("Olivier", "Agrumes")
TIRAGE, SECRET, LECTURE = (cfg.TABLES / f"controle_photo_{n}.csv" for n in ("tirage", "annonce", "lecture"))


def tirage():
    r = lire_gpkg(cfg.TABLES.parent / "carte_tadla.gpkg")
    rng = np.random.default_rng(cfg.GRAINE)
    # Une grande parcelle a plus de chances d'être tirée : la part trouvée est alors directement une part de surface
    choix = pd.concat([g.iloc[rng.choice(len(g), n, replace=False, p=g.ha / g.ha.sum())] for c, n in EFFECTIFS.items() for g in [r[(r.culture == c) & (r.ha >= 0.1)]]])
    choix = choix.iloc[rng.permutation(len(choix))].reset_index(drop=True)
    choix.insert(0, "rang", np.arange(1, len(choix) + 1))
    choix[["rang", "id"]].to_csv(TIRAGE, index=False)
    choix[["rang", "id", "culture", "sans_regle", "confiance", "ha", "arbres"]].round(2).to_csv(SECRET, index=False)
    print(len(choix), "parcelles tirées. Lance maintenant qgis/scripts/photos_carte.py dans QGIS.")


def bilan(tirages=2000):
    """Part de la surface qui porte vraiment des arbres, dans chaque culture annoncée, puis sur toute la carte."""
    d = pd.read_csv(SECRET).merge(pd.read_csv(LECTURE), on="rang")
    d = d[d.lecture != "illisible"].copy()  # « arbres », « pas d'arbres » ou « bâti »
    d["arbre_vu"] = d.lecture == "arbres"
    ha = pd.read_csv(cfg.TABLES / "carte_surfaces.csv").set_index("culture").Total
    t = d.groupby("culture").agg(parcelles=("arbre_vu", "size"), avec_arbres=("arbre_vu", "sum"))
    t["part"] = t.avec_arbres / t.parcelles
    t["ha_carte"] = ha.reindex(t.index)
    t["ha_avec_arbres"] = t.part * t.ha_carte
    rng = np.random.default_rng(cfg.GRAINE)
    total, juste = [], []
    for _ in range(tirages):  # on retire au sort dans chaque culture pour connaître l'incertitude
        p = rng.binomial(t.parcelles, t.part) / t.parcelles
        total.append((p * t.ha_carte).sum())
        juste.append((np.where(t.index.isin(VERGERS), p, 1 - p) * t.ha_carte).sum() / t.ha_carte.sum())
    t["ha_bas"], t["ha_haut"] = (binom.ppf(q, t.parcelles, t.part) / t.parcelles * t.ha_carte for q in (0.025, 0.975))
    t.round(3).to_csv(cfg.TABLES / "controle_photo_bilan.csv")
    # La confiance annoncée dit-elle vrai loin des routes ? Et la règle des arbres a-t-elle eu raison ?
    a, corrige = d[d.culture == "Agrumes"], d[(d.sans_regle == "Olivier") & (d.culture != "Olivier")]
    detail = {f"agrumes, confiance {n}": g for n, g in (("80 % et plus", a[a.confiance >= 0.8]), ("moins de 80 %", a[a.confiance < 0.8]))} | {"olivier refusé par la règle": corrige}
    detail = pd.DataFrame([dict(groupe=n, photos=len(g), avec_arbres=int(g.arbre_vu.sum())) for n, g in detail.items()])
    detail.to_csv(cfg.TABLES / "controle_photo_detail.csv", index=False)
    bas, haut = np.percentile(total, [2.5, 97.5])
    jb, jh = np.percentile(juste, [2.5, 97.5])
    exact = (np.where(t.index.isin(VERGERS), t.part, 1 - t.part) * t.ha_carte).sum() / t.ha_carte.sum()
    s = pd.DataFrame([dict(parcelles=len(d), illisibles=len(pd.read_csv(LECTURE)) - len(d), accord=exact, accord_bas=jb, accord_haut=jh, vergers_carte=t.ha_carte[t.index.isin(VERGERS)].sum(),
                           vergers_photo=t.ha_avec_arbres.sum(), vergers_bas=bas, vergers_haut=haut)])
    s.round(3).to_csv(cfg.TABLES / "controle_photo_resume.csv", index=False)
    print(t.round(2).to_string(), "\n", detail.to_string(), "\n", s.round(3).T.to_string())


if __name__ == "__main__":
    {"tirage": tirage, "bilan": bilan}[(sys.argv[1:] or ["bilan"])[0]]()
