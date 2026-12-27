"""Étape 7 - Contrôler les étiquettes avec les courbes de NDVI.

Question : une parcelle notée « sol nu » en décembre a-t-elle été semée ensuite ? Si oui,
sa culture est inconnue, et on ne peut pas l'apprendre comme « non cultivée ».
Sortie : donnees/traitees/parcelles_modele.gpkg, avec les colonnes « usage » et « raison ».
"""
import numpy as np
import pandas as pd

import config as cfg
from jeu import TAILLE_BLOC, combler, rapport
from outils import ecrire_gpkg, lire_gpkg

HAUSSE, NIVEAU = 0.25, 0.45  # la parcelle a verdi : +0,25 après le relevé, et au moins 0,45
FIN_MAI = 27                 # période de 10 jours où la campagne d'hiver se termine

if __name__ == "__main__":
    p = lire_gpkg(cfg.TRAITE / "parcelles.gpkg")
    z = np.load(cfg.TRAITE / "series.npz")
    assert (z["num"] == p.num.to_numpy()).all()
    vide = np.isnan(z["s2"][:, :, 0]).all(1)
    x = combler(z["s2"], 0, 39)
    ndvi = rapport(x[:, :, 6], x[:, :, 2])

    centre = p.geometry.centroid
    p["bloc"] = (centre.x // TAILLE_BLOC).astype(int).astype(str) + "_" + (centre.y // TAILLE_BLOC).astype(int).astype(str)
    p["pixels_purs"] = z["pure"]
    p["ndvi_max"] = np.nanmax(np.where(vide[:, None], 0, ndvi), 1).round(3)
    debut = pd.to_datetime((p.campagne - 1).astype(str) + "-09-01")
    p["periode_releve"] = ((pd.to_datetime(p.date) - debut).dt.days // 10).clip(0, 38)

    p["usage"], p["raison"] = "oui", ""
    p.loc[vide, ["usage", "raison"]] = ["non", "aucune image claire"]
    etat = p.culture.isin(["Sol nu", "Adventices"]) & (p.region != "Gharb") & (p.periode_releve < 18)  # avant mars
    for i in np.flatnonzero(etat):
        k = p.periode_releve[i]
        apres = ndvi[i, k:FIN_MAI + 1].max()
        if apres - ndvi[i, k] > HAUSSE and apres >= NIVEAU:
            p.loc[i, ["usage", "raison"]] = ["non", "verdie après le relevé : culture inconnue"]
    p.loc[(p.categorie == "Association") & (p.usage == "oui"), "raison"] = "association : analysée à part"

    ecrire_gpkg(p, cfg.TRAITE / "parcelles_modele.gpkg", "parcelles")
    bilan = (p[p.culture.isin(["Sol nu", "Adventices"])].groupby(["region", "campagne", "culture"])
             .agg(parcelles=("num", "size"), retirees=("usage", lambda u: (u == "non").sum()),
                  ndvi_max_median=("ndvi_max", "median")).reset_index())
    bilan.to_csv(cfg.TABLES / "controle_sol_nu.csv", index=False)
    print(bilan.to_string(index=False))
    plates = p[(p.usage == "oui") & p.categorie.isin(["Annuelle"])].assign(plate=lambda t: t.ndvi_max < cfg.PLAT)
    t = plates.groupby(["culture", "region", "campagne"]).plate.agg(["size", "sum"]).reset_index()
    t.columns = ["culture", "region", "campagne", "parcelles", "sans_vegetation_visible"]
    t = t[t.sans_vegetation_visible > 0].sort_values("sans_vegetation_visible", ascending=False)
    t.to_csv(cfg.TABLES / "cultures_sans_vegetation.csv", index=False)
    print(f"\ncultures annuelles dont le NDVI ne dépasse jamais {cfg.PLAT} (gardées et signalées) :")
    print(t.head(15).to_string(index=False))
    print("\n", p.usage.value_counts().to_dict(), p[p.usage == "non"].raison.value_counts().to_dict(), "blocs :", p.bloc.nunique())
