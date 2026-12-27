"""Étape 4 - Préparer les parcelles à envoyer dans Earth Engine.

On n'envoie que des contours numérotés, sans aucune étiquette. Deux versions de chaque
parcelle : entière (tampon 0) et rétrécie de 10 m (tampon 10), pour mesurer l'effet des bords.
"""
import shutil
import tempfile
from pathlib import Path

import geopandas as gpd
import pandas as pd

import config as cfg
from outils import ecrire_gpkg, lire_gpkg

if __name__ == "__main__":
    p = lire_gpkg(cfg.TRAITE / "parcelles.gpkg")
    if "num" not in p:
        p.insert(0, "num", range(1, len(p) + 1))
        ecrire_gpkg(p, cfg.TRAITE / "parcelles.gpkg", "parcelles")
    base = p[["num", "campagne", "geometry"]].rename(columns={"campagne": "camp"})
    entieres = base.assign(tampon=0)
    reduites = base.assign(tampon=10, geometry=base.buffer(-10))
    reduites = reduites[~reduites.is_empty & (reduites.area >= 400)]  # au moins 4 pixels de 10 m
    print(f"{len(entieres)} parcelles entières, {len(reduites)} encore assez grandes après un retrait de 10 m")
    envoi = gpd.GeoDataFrame(pd.concat([entieres, reduites], ignore_index=True), crs=p.crs).to_crs(4326)
    sortie = cfg.SATELLITE / "parcelles_earth_engine.zip"
    with tempfile.TemporaryDirectory() as t:
        envoi.to_file(Path(t) / "parcelles_ee.shp")
        shutil.make_archive(str(Path(t).parent / "parcelles_earth_engine"), "zip", t)
    shutil.copyfile(Path(tempfile.gettempdir()) / "parcelles_earth_engine.zip", sortie)
    print(sortie.name, f"{sortie.stat().st_size / 1e6:.2f} Mo")
