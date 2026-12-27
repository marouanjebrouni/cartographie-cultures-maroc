"""Étape 1 - Télécharger la vérité terrain, vérifier les archives, les ouvrir.

Entrée : figshare 28486022 (Ouassanouan et al., 2026).
Sortie : les polygones, et les séries Sentinel-2 2024 des auteurs en un seul fichier.
"""
import hashlib
import io
import subprocess
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

import config as cfg

BANDES = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12"]


def telecharger(nom, numero, md5):
    """Télécharge l'archive si elle manque, puis compare son empreinte à celle de figshare."""
    chemin = cfg.VERITE / nom
    if not chemin.exists():
        print(f"téléchargement de {nom}...")
        urllib.request.urlretrieve(cfg.FIGSHARE + numero, chemin)
    lu = hashlib.md5(chemin.read_bytes()).hexdigest()
    if lu != md5:
        raise SystemExit(f"{nom} est abîmé (empreinte {lu}). Supprime-le et relance.")
    print(f"{nom} : {chemin.stat().st_size / 1e6:.1f} Mo, empreinte correcte")
    return chemin


def fichiers(archive):
    """Parcourt une archive .rar et rend (chemin interne, contenu) pour chaque fichier."""
    try:
        import libarchive
    except (ImportError, OSError, TypeError):  # absente ou incomplète sous Windows : on prend la commande tar du système
        with tempfile.TemporaryDirectory() as t:
            subprocess.run(["tar", "-xf", str(archive), "-C", t], check=True)
            for f in sorted(Path(t).rglob("*")):
                if f.is_file():
                    yield f.relative_to(t), f.read_bytes()
        return
    with libarchive.file_reader(str(archive)) as contenu:
        for element in contenu:
            if element.isfile:
                yield Path(element.pathname), b"".join(element.get_blocks())


def ouvrir_polygones(archive):
    dossier = cfg.PARCELLES_BRUTES.parent
    dossier.mkdir(exist_ok=True)
    for chemin, octets in fichiers(archive):
        (dossier / chemin.name).write_bytes(octets)
    print("polygones :", ", ".join(sorted(p.name for p in dossier.iterdir())))


def regrouper_series(archive):
    """Les auteurs donnent un fichier CSV par parcelle : on les réunit en un tableau compact."""
    morceaux = []
    for chemin, octets in fichiers(archive):
        if ".ipynb_checkpoints" in chemin.parts:  # copies automatiques de Jupyter
            continue
        t = pd.read_csv(io.BytesIO(octets))
        t.insert(0, "parcel_id", chemin.stem.replace("_S2_timeseries", ""))
        morceaux.append(t)
    t = pd.concat(morceaux, ignore_index=True).dropna(subset=["B4", "B8"])
    ident, code = np.unique(t.parcel_id, return_inverse=True)
    sortie = cfg.VERITE / "s2_auteurs_2024.npz"
    np.savez_compressed(
        sortie, parcel_id=ident.astype(str), code=code.astype("uint16"), noms=np.array(BANDES),
        jour=(pd.to_datetime(t.date) - pd.Timestamp("2024-01-01")).dt.days.to_numpy("int16"),
        bandes=t[BANDES].round().clip(0, 65535).to_numpy("uint16"), ndvi=t.NDVI.to_numpy("float32"))
    print(f"séries des auteurs : {len(ident)} parcelles, {len(t)} lignes, {sortie.stat().st_size / 1e6:.1f} Mo")


if __name__ == "__main__":
    chemins = [telecharger(nom, *infos) for nom, infos in cfg.ARCHIVES.items()]
    ouvrir_polygones(chemins[0])
    regrouper_series(chemins[1])
