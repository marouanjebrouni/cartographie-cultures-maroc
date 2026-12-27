"""Étape 2 - Nettoyer la vérité terrain et compter ce qu'on garde.

Chaque retrait est écrit dans resultats/tables/bilan_nettoyage.csv avec sa raison.
Rien n'est retiré en silence.
"""
import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

import config as cfg
from outils import ecrire_gpkg

bilan = []


def noter(etape, avant, apres, raison):
    bilan.append(dict(etape=etape, parcelles_avant=avant, retirees=avant - apres, gardees=apres, raison=raison))
    print(f"{etape:<42} {avant:>6} -> {apres:>6}   ({avant - apres} retirées)")


def plus_grand_morceau(forme):
    """make_valid peut rendre plusieurs morceaux : on garde le plus grand polygone."""
    morceaux = [m for m in getattr(forme, "geoms", [forme]) if m.geom_type in ("Polygon", "MultiPolygon")]
    morceaux = [p for m in morceaux for p in getattr(m, "geoms", [m])]
    return max(morceaux, key=lambda p: p.area)


def etiqueter(p):
    """Passe des trois colonnes d'origine (crop, season, tree) à une étiquette claire.

    La colonne s'appelle « categorie » et pas « type » : GeoPandas a déjà un attribut
    « type » (la forme du contour), et il passerait devant notre colonne sans prévenir.
    """
    saison, arbre = p.season.map(cfg.CULTURES), p.tree.map(cfg.CULTURES)
    inconnues = set(p.season.dropna()) | set(p.tree.dropna())
    print("étiquettes sans traduction :", sorted(inconnues - set(cfg.CULTURES)))
    p["categorie"] = p.crop.map({"Seasonal Crop": "Annuelle", "Trees": "Arbres", "Trees + Seasonal": "Association",
                            "Bare soil": "Sol nu", "Weed": "Adventices", "Water": "Eau"})
    # Vergers où une culture annuelle est aussi déclarée : ce sont des associations
    p.loc[(p.categorie == "Arbres") & saison.notna() & (saison != arbre), "categorie"] = "Association"
    p["culture"] = np.select(
        [p.categorie == "Annuelle", p.categorie == "Arbres", p.categorie == "Association"],
        [saison, arbre, arbre + " + " + saison], default=p.categorie)
    p.loc[p.culture.isna() | (p.culture == "nan"), "culture"] = None
    return p


def paires_superposees(p):
    """Toutes les paires de parcelles qui se recouvrent, avec la part de la plus petite."""
    j = gpd.sjoin(p[["geometry"]], p[["geometry"]], predicate="intersects")
    a, b = j.index.to_numpy(), j.index_right.to_numpy()
    a, b = a[a < b], b[a < b]
    commun = p.geometry.loc[a].reset_index(drop=True).intersection(p.geometry.loc[b].reset_index(drop=True)).area
    return pd.DataFrame(dict(a=a, b=b, part=commun.to_numpy() / 1e4 / np.minimum(p.ha.loc[a].to_numpy(), p.ha.loc[b].to_numpy())))


if __name__ == "__main__":
    p = gpd.read_file(cfg.PARCELLES_BRUTES)
    print(f"{len(p)} lignes lues, système {p.crs.to_string()}")

    # 1. Géométries
    n = len(p)
    p = p[p.geometry.notna() & ~p.geometry.is_empty].to_crs(cfg.UTM)
    noter("1. Géométrie vide", n, len(p), "aucun contour : impossible de lire une image")
    casses = ~p.geometry.is_valid | (p.geom_type != "Polygon")
    p.loc[casses, "geometry"] = p.loc[casses, "geometry"].make_valid().map(plus_grand_morceau)
    print(f"   {casses.sum()} contours réparés (croisés ou en plusieurs morceaux)")
    p["ha"] = p.area / 1e4

    # 2. Étiquettes
    p = etiqueter(p.reset_index(drop=True))
    p["region"], p["irrigation"] = p.zone.map(cfg.REGIONS), p.irrigation.str.lower().map(cfg.IRRIGATION)
    n = len(p)
    p = p[p.culture.notna()]
    noter("2. Étiquette illisible", n, len(p), "valeur « Value » ou culture non renseignée")
    n = len(p)
    p = p[p.categorie != "Eau"]
    noter("3. Plans d'eau", n, len(p), "ce ne sont pas des parcelles agricoles")

    # 3. Campagne : un relevé de décembre 2024 appartient à la campagne 2024-2025
    p["date"] = pd.to_datetime(p.date)
    p["campagne"] = p.date.dt.year + (p.date.dt.month >= cfg.MOIS_DEBUT_CAMPAGNE)

    # 4. Parcelles superposées
    p = p.reset_index(drop=True)
    s = paires_superposees(p)
    s = s[s.part >= cfg.CHEVAUCHEMENT_MAX]
    s["meme_campagne"] = p.campagne.loc[s.a].to_numpy() == p.campagne.loc[s.b].to_numpy()
    s["meme_culture"] = p.culture.loc[s.a].to_numpy() == p.culture.loc[s.b].to_numpy()
    print(s.groupby(["meme_campagne", "meme_culture"]).size().rename("paires").reset_index().to_string(index=False))
    s.assign(id_a=p.parcel_id.loc[s.a].to_numpy(), id_b=p.parcel_id.loc[s.b].to_numpy(),
             culture_a=p.culture.loc[s.a].to_numpy(), culture_b=p.culture.loc[s.b].to_numpy()
             ).drop(columns=["a", "b"]).to_csv(cfg.TABLES / "parcelles_superposees.csv", index=False)
    # Même endroit = même « champ », même si la campagne change : sert à éviter les fuites de données
    lien = coo_matrix((np.ones(len(s)), (s.a, s.b)), shape=(len(p), len(p)))
    p["champ"] = connected_components(lien, directed=False)[1]
    conflit = s[s.meme_campagne & ~s.meme_culture]
    double = s[s.meme_campagne & s.meme_culture]
    n, contradictoires = len(p), set(conflit.a) | set(conflit.b)
    p = p.drop(index=contradictoires)
    noter("4. Superposées, cultures différentes", n, len(p), "même campagne, deux réponses : on ne sait pas laquelle est juste")
    n, copies = len(p), {b if p.ha.get(a, 0) >= p.ha.get(b, 0) else a for a, b in zip(double.a, double.b)
                         if a in p.index and b in p.index}
    p = p.drop(index=copies)
    noter("5. Superposées, même culture", n, len(p), "la même parcelle relevée deux fois : on garde la plus grande")

    p = p.drop(columns=["crop", "season", "tree", "zone", "photo"]).rename(
        columns={"parcel_id": "id", "btw_lines": "ecart_lignes", "btw_trees": "ecart_arbres", "height": "hauteur_arbre",
                 "diameter": "diametre_arbre", "cp_height": "hauteur_culture"}).reset_index(drop=True)
    p.loc[p.hauteur_culture > 500, "hauteur_culture"] = np.nan  # une valeur de 20 999 960 cm
    p["date"] = p.date.dt.strftime("%Y-%m-%d")
    ecrire_gpkg(p, cfg.TRAITE / "parcelles.gpkg", "parcelles")
    pd.DataFrame(bilan).to_csv(cfg.TABLES / "bilan_nettoyage.csv", index=False)
    (p.groupby(["culture", "region", "campagne"]).size().rename("parcelles").reset_index()
     .to_csv(cfg.TABLES / "effectifs.csv", index=False))
    t = pd.crosstab(p.culture, [p.region, p.campagne], margins=True, margins_name="Total")
    print(t.sort_values("Total", ascending=False).head(25).to_string())
