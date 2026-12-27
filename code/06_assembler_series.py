"""Étape 6 - Assembler les tableaux d'Earth Engine en séries régulières.

Entrée : les 22 fichiers CSV de l'étape 5, dans donnees/brutes/satellite/earth_engine/.
Sortie : donnees/traitees/series.npz, une ligne par parcelle, même ordre que parcelles.gpkg.
"""
import numpy as np
import pandas as pd

import config as cfg
from outils import lire_gpkg

DOSSIER = cfg.SATELLITE / "earth_engine"
OPTIQUE = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
RADAR = ["VVa", "VHa", "VVd", "VHd"]
NB = 39  # périodes de 10 jours, de septembre à septembre


def lire(prefixe, campagne, tampon, bandes, numeros):
    """Réunit les trois morceaux d'un capteur dans un cube parcelle x période x bande."""
    cube = np.full((len(numeros), NB, len(bandes)), np.nan, "float32")
    rang = pd.Series(np.arange(len(numeros)), index=numeros)
    for premier in ("00", "13", "26"):
        t = pd.read_csv(DOSSIER / f"{prefixe}_{campagne}_t{tampon}_p{premier}.csv").set_index("num")
        for k in range(int(premier), int(premier) + 13):
            for b, nom in enumerate(bandes):
                colonne = f"{nom}_{k:02d}"
                if colonne in t:  # une période sans aucune image claire ne crée pas de colonne
                    cube[rang.loc[t.index].to_numpy(), k, b] = t[colonne].to_numpy("float32")
    return cube


def assembler(prefixe, tampon, bandes, p):
    cube = np.full((len(p), NB, len(bandes)), np.nan, "float32")
    for campagne in sorted(p.campagne.unique()):
        ici = (p.campagne == campagne).to_numpy()
        cube[ici] = lire(prefixe, campagne, tampon, bandes, p.num[ici].to_numpy())
    return cube


def arrondir(v, pas):
    """Garde la précision utile : 0,0001 de réflectance, 0,002 dB. Sans cela, le dernier chiffre change d'un ordinateur à l'autre."""
    return (np.round(v * pas) / pas).astype("float32")


def ecrire(fichier, **neuf):
    """Si le fichier existe déjà et ne diffère du nouveau que par l'arrondi, on le garde : les modèles repartent
    alors exactement des mêmes nombres, et redonnent les mêmes scores. Pour le refaire, efface-le."""
    def pareil(a, b):
        return a.shape == b.shape and (np.allclose(a, b, rtol=1e-3, atol=1.01e-4, equal_nan=True) if a.dtype.kind == "f" else (a == b).all())

    if fichier.exists():
        with np.load(fichier, allow_pickle=True) as vieux:
            if set(vieux.files) == set(neuf) and all(pareil(vieux[k], v) for k, v in neuf.items()):
                print("séries déjà présentes et identiques à l'arrondi près : fichier gardé")
                return
    np.savez_compressed(fichier, **neuf)


if __name__ == "__main__":
    p = lire_gpkg(cfg.TRAITE / "parcelles.gpkg")
    s2 = {t: assembler("s2", t, OPTIQUE, p) / 1e4 for t in (10, 0)}
    s1 = assembler("s1", 10, RADAR, p) / 1e5

    # Une parcelle trop étroite n'a pas de pixel intérieur : on la garde avec sa moyenne entière,
    # et on le note dans « pure » pour étudier plus tard l'effet des bords.
    interieur = p.geometry.buffer(-10)
    pure = (~interieur.is_empty & (interieur.area >= 400)).to_numpy()
    s2_modele = np.where(np.isnan(s2[10]) & ~pure[:, None, None], s2[0], s2[10])

    aef = np.full((len(p), 2, 64), np.nan, "float32")  # année du semis, année de la récolte
    for campagne in sorted(p.campagne.unique()):
        for i, annee in enumerate((campagne - 1, campagne)):
            t = pd.read_csv(DOSSIER / f"aef_{campagne}_annee{annee}.csv").set_index("num")
            ici = np.flatnonzero((p.campagne == campagne) & p.num.isin(t.index))
            aef[ici, i] = t.loc[p.num.to_numpy()[ici], [f"A{k:02d}" for k in range(64)]].to_numpy("float32")

    ecrire(cfg.TRAITE / "series.npz", num=p.num.to_numpy(), s2=arrondir(s2_modele, 1e4), s2_entiere=arrondir(s2[0], 1e4),
           s1=10 ** (arrondir(10 * np.log10(s1), 500) / 10), aef=arrondir(aef, 3e4), pure=pure, optique=np.array(OPTIQUE), radar=np.array(RADAR))
    bilan = []
    for campagne, g in p.groupby("campagne"):
        i = g.index.to_numpy()
        bilan.append(dict(campagne=campagne, parcelles=len(i), avec_pixels_purs=int(pure[i].sum()),
                          periodes_claires_s2=float((~np.isnan(s2_modele[i, :, 0])).sum(1).mean()),
                          periodes_radar=float((~np.isnan(s1[i]).all(2)).sum(1).mean()),
                          sans_optique=int(np.isnan(s2_modele[i, :, 0]).all(1).sum()),
                          sans_radar=int(np.isnan(s1[i]).all((1, 2)).sum()),
                          sans_aef=int(np.isnan(aef[i]).any((1, 2)).sum())))
    b = pd.DataFrame(bilan).round(1)
    b.to_csv(cfg.TABLES / "bilan_extraction.csv", index=False)
    print(b.to_string(index=False))
    trous = pd.DataFrame({c: np.isnan(s2_modele[(p.campagne == c).to_numpy()][:, :, 0]).mean(0) for c in (2024, 2025)}).round(2)
    trous.index.name = "periode"
    trous.to_csv(cfg.TABLES / "trous_nuages.csv")
    print("part des parcelles sans image claire, par période de 10 jours")
    print(trous.T.to_string())
