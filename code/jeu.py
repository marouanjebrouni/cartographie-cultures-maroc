"""Jeu de données des modèles : étiquettes, séries sans trou, variables, découpages.

Tous les modèles passent par ce fichier. Ils reçoivent donc exactement les mêmes
parcelles, les mêmes images et les mêmes examens : c'est la condition pour les comparer.
"""
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

import config as cfg
from outils import lire_gpkg

# Une période dure 10 jours. La période 0 commence le 1er septembre.
SAISONS = {
    "hiver": dict(regions=["Doukkala", "Tadla", "Haouz", "Settat", "Souss"], debut=0, fin=30,  # septembre -> fin juin
                  classes=["Blé", "Luzerne", "Betterave", "Pomme de terre", "Maïs", "Olivier", "Agrumes", "Non cultivé", "Autres"]),
    "ete": dict(regions=["Gharb"], debut=12, fin=36,  # janvier -> fin août
                classes=["Maïs", "Arachide et pois", "Canne à sucre", "Agrumes", "Luzerne", "Avocatier", "Non cultivé", "Autres"]),
}
TAILLE_BLOC = 5000        # mètres
PART_REGLAGE = 0.25       # part des blocs mis de côté pour régler les modèles
INDICES = ["NDVI", "EVI", "NDWI", "NDMI", "NDRE", "NBR2", "PSRI"]


def rapport(a, b):
    return (a - b) / (a + b + 1e-6)


def combler(cube, debut, fin):
    """Coupe la série à la date « fin », puis remplit les trous avec les images restantes.

    On coupe AVANT de remplir : sinon une image de mai aiderait à reconstruire avril,
    et la courbe de précocité serait trop belle.
    """
    x = cube[:, debut:fin].copy()
    temps = np.arange(x.shape[1])
    for serie in x:
        for b in range(x.shape[2]):
            vu = ~np.isnan(serie[:, b])
            if vu.any():
                serie[:, b] = np.interp(temps, temps[vu], serie[vu, b])
    if x.shape[1] >= 3:  # lissage léger : un quart, un demi, un quart
        bord = np.pad(x, ((0, 0), (1, 1), (0, 0)), mode="edge")
        x = 0.25 * bord[:, :-2] + 0.5 * bord[:, 1:-1] + 0.25 * bord[:, 2:]
    return x


def indices(x):
    """x : parcelle x temps x (B2 B3 B4 B5 B6 B7 B8 B8A B11 B12), réflectances entre 0 et 1."""
    b2, b3, b4, b5, b6, _, b8, b8a, b11, b12 = np.moveaxis(x, 2, 0)
    evi = 2.5 * (b8 - b4) / (b8 + 6 * b4 - 7.5 * b2 + 1)
    return np.stack([rapport(b8, b4), np.clip(evi, -1, 1.5), rapport(b3, b8), rapport(b8a, b11), rapport(b8a, b5),
                     rapport(b11, b12), np.clip((b4 - b2) / (b6 + 1e-6), -1, 1)], -1)


def radar(s1):
    """Moyenne des deux orbites en valeurs naturelles, puis passage en décibels."""
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # une date sans passage radar reste vide, on la comble ensuite
        vv = np.nanmean(s1[:, :, [0, 2]], 2)
        vh = np.nanmean(s1[:, :, [1, 3]], 2)
        vv, vh = 10 * np.log10(vv), 10 * np.log10(vh)
    return np.stack([vv, vh, vh - vv], -1)


def phenologie(ndvi):
    """Dates et formes de la courbe de NDVI : quand elle monte, quand elle descend, de combien."""
    n, t = ndvi.shape
    temps = np.arange(t)
    haut, bas = ndvi.max(1), ndvi.min(1)
    sommet = ndvi.argmax(1)
    seuil = (bas + 0.5 * (haut - bas))[:, None]
    au_dessus = ndvi >= seuil
    debut = au_dessus.argmax(1)
    fin = t - 1 - au_dessus[:, ::-1].argmax(1)
    pente = np.diff(ndvi, axis=1)
    baisses = ((pente[:, :-1] > 0.02) & (pente[:, 1:] < -0.02)).sum(1)  # nombre de sommets : la luzerne coupée en a plusieurs
    return np.column_stack([haut, bas, haut - bas, sommet, debut, fin, fin - debut, ndvi.mean(1), ndvi.std(1),
                            np.maximum(pente.max(1), 0), np.minimum(pente.min(1), 0), baisses,
                            (ndvi > 0.5).mean(1), (ndvi * temps).sum(1) / (ndvi.sum(1) + 1e-6)])


NOMS_PHENO = ["NDVI max", "NDVI min", "amplitude", "date du sommet", "début de saison", "fin de saison", "durée",
              "NDVI moyen", "écart-type", "montée la plus rapide", "baisse la plus rapide", "nombre de sommets",
              "part du temps au-dessus de 0,5", "date moyenne"]


@dataclass
class Jeu:
    p: pd.DataFrame       # une ligne par parcelle
    y: np.ndarray         # étiquette en toutes lettres
    classes: list
    optique: np.ndarray   # parcelle x temps x 17 (10 bandes + 7 indices)
    radar: np.ndarray     # parcelle x temps x 3
    aef: np.ndarray       # parcelle x 128 (deux années AlphaEarth)
    reglage: np.ndarray   # vrai pour les parcelles réservées au réglage

    def tableau(self, sources=("optique", "radar")):
        """Version à plat pour le machine learning : une colonne par date et par bande."""
        morceaux = []
        if "optique" in sources:
            morceaux += [self.optique.reshape(len(self.y), -1), phenologie(self.optique[:, :, 10])]
        if "radar" in sources:
            morceaux.append(self.radar.reshape(len(self.y), -1))
        if "aef" in sources:
            morceaux.append(self.aef)
        return np.nan_to_num(np.concatenate(morceaux, 1)).astype("float32")

    def cube(self, sources=("optique", "radar")):
        """Version en série pour le deep learning : parcelle x temps x canal."""
        return np.nan_to_num(np.concatenate([getattr(self, s) for s in sources if s != "aef"], 2)).astype("float32")

    def noms_colonnes(self, sources=("optique", "radar")):
        noms, t = [], self.optique.shape[1]
        if "optique" in sources:
            noms += [f"{b}|{k}" for k in range(t) for b in cfg.BANDES_S2 + INDICES] + [f"{n}|-" for n in NOMS_PHENO]
        if "radar" in sources:
            noms += [f"{b}|{k}" for k in range(t) for b in ("VV", "VH", "VH-VV")]
        if "aef" in sources:
            noms += [f"AEF{a}_{k}|-" for a in (1, 2) for k in range(64)]
        return noms


def etiquettes(p, saison):
    s = SAISONS[saison]
    y = p.culture.where(p.culture.isin(s["classes"]), "Autres")
    y = y.mask(p.culture.isin(["Sol nu", "Adventices"]), "Non cultivé")
    if saison == "ete":
        y = y.mask(p.culture.isin(["Arachide", "Petit pois"]), "Arachide et pois")
    return y.to_numpy(str)


def charger(saison="hiver", fin=None, version="s2"):
    """Charge une saison. « fin » coupe la série plus tôt (étude de précocité)."""
    s = SAISONS[saison]
    fin = fin or s["fin"]
    p = lire_gpkg(cfg.TRAITE / "parcelles_modele.gpkg")
    z = np.load(cfg.TRAITE / "series.npz")
    garder = p.region.isin(s["regions"]).to_numpy() & (p.categorie != "Association").to_numpy() & (p.usage == "oui").to_numpy()
    p = p[garder]
    rang = pd.Series(np.arange(len(z["num"])), index=z["num"]).loc[p.num].to_numpy()
    optique = combler(z[version][rang], s["debut"], fin)
    optique = np.concatenate([optique, indices(optique)], -1)
    onde = combler(radar(z["s1"][rang]), s["debut"], fin)
    p = p.reset_index(drop=True)
    return Jeu(p, etiquettes(p, saison), s["classes"], optique.astype("float32"), onde.astype("float32"),
               z["aef"][rang].reshape(len(p), -1), reglage(p, saison))


def reglage(p, saison):
    """Blocs mis de côté pour choisir les réglages. Jamais Tadla (test C) ni la campagne 2025 (test D)."""
    source = (p.campagne == 2024) & (p.region != "Tadla")
    blocs = np.sort(p.bloc[source].unique())
    tirage = np.random.default_rng(cfg.GRAINE).permutation(blocs)
    choisis = set(tirage[: int(PART_REGLAGE * len(blocs))])
    return (source & p.bloc.isin(choisis)).to_numpy()


def partager(j, saison, plis):
    """Les cinq groupes des examens A et B. Ils sont écrits une fois dans « plis.csv », puis relus :
    deux versions de scikit-learn ne mélangent pas pareil, et tous les modèles doivent passer le même examen."""
    f = cfg.TRAITE / "plis.csv"
    connus = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["saison", "num", "A", "B"])
    ici = connus[connus.saison == saison].set_index("num")
    if not j.p.num.isin(ici.index).all():
        ici = pd.DataFrame(index=pd.Index(j.p.num, name="num"))
        for nom, groupe in (("A", j.p.champ), ("B", j.p.bloc)):
            ici[nom] = -1
            for k, (_, t) in enumerate(StratifiedGroupKFold(plis, shuffle=True, random_state=cfg.GRAINE).split(j.y, j.y, groupe)):
                ici.iloc[t, ici.columns.get_loc(nom)] = k
        pd.concat([connus[connus.saison != saison], ici.reset_index().assign(saison=saison)[["saison", "num", "A", "B"]]]).to_csv(f, index=False)
    return ici.loc[j.p.num, ["A", "B"]]


def examens(j, saison="hiver", plis=5):
    """Rend les examens sous la forme {nom: [(apprentissage, test), ...]}.

    Les parcelles de réglage servent à apprendre, jamais à noter.
    """
    n = np.arange(len(j.y))
    sortie, partage = {}, partager(j, saison, plis)
    for nom in "AB":
        pli = partage[nom].to_numpy()
        sortie[nom] = [(n[pli != k], n[(pli == k) & ~j.reglage]) for k in range(plis)]
    if saison == "hiver":
        region, campagne = j.p.region.to_numpy(), j.p.campagne.to_numpy()
        for r in ("Tadla", "Haouz", "Doukkala", "Settat", "Souss"):
            sortie[f"C {r}"] = [(n[region != r], n[(region == r) & ~j.reglage])]
        d = region == "Doukkala"
        sortie["D"] = [(n[d & (campagne == 2024)], n[d & (campagne == 2025)])]
        sortie["D bis"] = [(n[campagne == 2024], n[d & (campagne == 2025)])]
    return sortie
