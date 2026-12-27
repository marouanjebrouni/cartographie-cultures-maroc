"""Essayer le modèle final tout de suite, sans rien télécharger.

    python code/essayer_le_modele.py

Le script lit un coin du Tadla de 6 km sur 4 (1 850 parcelles, une campagne d'images Sentinel-1 et Sentinel-2),
fait passer chaque série dans le réseau, applique la règle des arbres, puis compare ses réponses à la carte publiée.
Sortie : resultats/figures/essai_coin_tadla.png
"""
import json
import tempfile
import zipfile
from importlib import import_module

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np

import config as cfg
from style import COULEURS

carte = import_module("15_carte_tadla")

if __name__ == "__main__":
    z = np.load(cfg.RACINE / "donnees" / "exemple" / "coin_tadla.npz")
    vrai = lambda x, k: np.where(x < 0, np.nan, x).astype("float32") / k  # -1 : pas d'image claire à cette date
    x = carte.cube(vrai(z["s2"], 1e4), vrai(z["s1"], 1e5))
    print(f"{x.shape[0]} parcelles, {x.shape[1]} dates, {x.shape[2]} mesures par date")

    classes = np.array(json.loads((cfg.MODELES / "fiche_final.json").read_text(encoding="utf-8"))["classes"])
    proba = carte.regle_arbres(carte.predire(x), classes, z["arbres"], cfg.SEUIL_ARBRES)
    reponse, confiance = classes[proba.argmax(1)], proba.max(1)

    with tempfile.TemporaryDirectory() as t:
        with zipfile.ZipFile(cfg.RACINE / "donnees" / "tadla" / "carte_tadla_2023_2024.gpkg.zip") as a:
            fichier = a.extract("carte_tadla_2023_2024.gpkg", t)
        g = gpd.read_file(fichier).set_index("id").loc[z["id"]]
    champ = ~g.culture.isin(["Bâti", "Eau"]).to_numpy()  # les bâtiments et l'eau viennent de WorldCover, pas du réseau
    pareil = reponse[champ] == g.culture.to_numpy()[champ]
    print(f"même culture que sur la carte publiée : {pareil.sum()} parcelles sur {champ.sum()}")

    ha = g.ha[champ].groupby(reponse[champ]).sum().sort_values(ascending=False)
    for c, v in ha.items():
        print(f"  {c:<15} {v:6.0f} ha   confiance moyenne {confiance[champ][reponse[champ] == c].mean():.0%}")

    couleur = [COULEURS.get(c, "#4A4A4A") if k else "#4A4A4A" for c, k in zip(reponse, champ)]
    fig, ax = plt.subplots(figsize=(9, 6.6))
    g.plot(ax=ax, color=couleur, edgecolor="white", linewidth=0.25)
    ax.set_axis_off()
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=COULEURS[c]) for c in ha.index], labels=list(ha.index), loc="lower center", ncol=5, frameon=False)
    fig.savefig(cfg.FIGURES / "essai_coin_tadla.png", dpi=200, bbox_inches="tight")
    print("figure : resultats/figures/essai_coin_tadla.png")
