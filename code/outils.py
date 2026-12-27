"""Petites fonctions partagées par plusieurs scripts."""
import shutil
import tempfile
from pathlib import Path

import geopandas as gpd


def ecrire_gpkg(table, chemin, couche):
    """Écrit un GeoPackage dans un dossier temporaire, puis le copie à sa place.

    Un GeoPackage est une base SQLite : elle a besoin de verrouiller son fichier, ce que
    certains dossiers synchronisés ou partagés refusent. La copie évite ce blocage.
    """
    with tempfile.TemporaryDirectory() as t:
        provisoire = Path(t) / Path(chemin).name
        table.to_file(provisoire, layer=couche, driver="GPKG")
        shutil.copyfile(provisoire, chemin)


def lire_gpkg(chemin, couche=None):
    """Lit un GeoPackage à partir d'une copie temporaire (même raison que ci-dessus)."""
    with tempfile.TemporaryDirectory() as t:
        provisoire = Path(t) / Path(chemin).name
        shutil.copyfile(chemin, provisoire)
        return gpd.read_file(provisoire, layer=couche) if couche else gpd.read_file(provisoire)
