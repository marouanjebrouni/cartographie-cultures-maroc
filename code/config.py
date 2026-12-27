"""Réglages communs à tout le projet : dossiers, campagnes, cultures, graine.

Tous les scripts importent ce fichier. Pour changer une date, une classe ou un
dossier, on le fait ici et nulle part ailleurs.
"""
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
BRUT = RACINE / "donnees" / "brutes"
TRAITE = RACINE / "donnees" / "traitees"
VERITE = BRUT / "verite_terrain"
SATELLITE = BRUT / "satellite"
MODELES = RACINE / "modeles"
FIGURES = RACINE / "resultats" / "figures"
TABLES = RACINE / "resultats" / "tables"
CARTES = RACINE / "cartes"

for dossier in (VERITE, SATELLITE, TRAITE, MODELES, FIGURES, TABLES, CARTES):
    dossier.mkdir(parents=True, exist_ok=True)

GRAINE = 42
SEUIL_ARBRES = 40  # % d'arbres WorldCover qu'il faut pour accepter « Olivier ». Choisi à l'étape 15 ; refait sur un autre ordinateur, 20 gagne de très peu. On garde 40, que les photos confirment
PLAT = 0.30  # un NDVI qui reste sous ce seuil toute la campagne : aucune culture visible depuis l'espace

# --- Vérité terrain (Ouassanouan et al., 2026, figshare 28486022, version 2) ---
FIGSHARE = "https://ndownloader.figshare.com/files/"
ARCHIVES = {  # nom local : (numéro figshare, empreinte MD5 publiée par figshare)
    "parcelles_figshare_56267117.rar": ("56267117", "1ac667544cf3074e34f3bf95676b4fa1"),
    "sentinel2_figshare_56267120.rar": ("56267120", "d6b5f7bceecf44b3e44163183dcd864a"),
}
PARCELLES_BRUTES = VERITE / "polygones" / "lulc_fielddata.shp"
UTM = 32629  # UTM 29 Nord, en mètres : couvre tous les périmètres étudiés

REGIONS = {"Doukkala": "Doukkala", "Gharb": "Gharb", "Souss": "Souss",
           "Statte": "Settat", "Tadla": "Tadla", "el haouz": "Haouz"}

# --- Campagnes : « 2024 » veut dire semis à l'automne 2023, récolte en 2024 ---
# Un relevé de septembre à décembre appartient à la campagne de l'année suivante.
MOIS_DEBUT_CAMPAGNE = 9

# --- Traduction des étiquettes d'origine, fautes et doublons compris ---
CULTURES = {
    "Wheat": "Blé", "Barley": "Orge", "Corn": "Maïs", "Sorghum": "Sorgho", "Rice": "Riz",
    "Alfalfa": "Luzerne", "Beets": "Betterave", "Potatoes": "Pomme de terre", "Peas": "Petit pois",
    "Green Peas": "Petit pois", "Fava Beans": "Fève", "Beans": "Haricot", "Peanut": "Arachide",
    "Onions": "Oignon", "Tomatoes": "Tomate", "Sugarcane": "Canne à sucre", "Pumpkins": "Courge",
    "Squash": "Courge", "Calabash": "Courge", "Zucchini": "Courgette", "Melons": "Melon",
    "Watermelon": "Pastèque", "Pepper": "Poivron", "Eggplant": "Aubergine", "Cauliflower": "Chou-fleur",
    "Broccoli": "Chou-fleur", "Cabbage": "Chou", "Parsley": "Persil", "Carrots": "Carotte",
    "Turnips": "Navet", "Radishes": "Navet", "Fennel": "Fenouil", "Mint": "Menthe", "Anise": "Anis",
    "Sunflower": "Tournesol", "Rosemary": "Romarin", "Lettuce": "Laitue", "Artichokes": "Artichaut",
    "Papaya": "Papayer", "Oranges": "Agrumes",
    "Olives": "Olivier", "Citrus fruits": "Agrumes", "Argan": "Arganier", "Avocados": "Avocatier",
    "Grapes": "Vigne", "Peaches": "Pêcher", "Apricots": "Abricotier", "Apples": "Pommier",
    "Cactus": "Cactus", "Pomegranate": "Grenadier", "Pomegranates": "Grenadier", "Grenade": "Grenadier",
    "Figs": "Figuier", "Dates": "Palmier dattier", "Almonds": "Amandier", "Pear": "Poirier",
    "Pears": "Poirier", "Plums": "Prunier", "Oak": "Chêne", "Ricin": "Ricin", "Castor": "Ricin",
}
IRRIGATION = {"rainfed": "Pluvial", "flood irrigation": "Gravitaire", "basin irrigation": "Bassin",
              "drip irrigation": "Goutte à goutte", "sprinkler irrigation": "Aspersion",
              "pivot irrigation": "Pivot", "flood irrigationflood irrigation": "Gravitaire"}

BANDES_S2 = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]

# --- Contrôle des parcelles superposées ---
CHEVAUCHEMENT_MAX = 0.30  # part de la plus petite parcelle couverte par l'autre
