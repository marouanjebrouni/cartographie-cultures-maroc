"""L'apparence commune de toutes les figures : police du rapport, tailles, et une couleur fixe par culture."""
import locale

import matplotlib as mpl
import matplotlib.pyplot as plt

import config as cfg

COULEURS = {"Blé": "#D9A32B", "Luzerne": "#2F8F4E", "Betterave": "#8A3A6E", "Pomme de terre": "#6F8FD0", "Maïs": "#1F6F78",
            "Olivier": "#7D8133", "Agrumes": "#E2641E", "Non cultivé": "#B9AE98", "Autres": "#7A7A7A",
            "Arachide et pois": "#C98BB0", "Canne à sucre": "#4B4E8F", "Avocatier": "#5B3A29"}
MODELES = {"Naïf (NDVI moyen)": "#9A9A9A", "Régression logistique": "#C7A24A", "SVM": "#1F6F78", "Forêt aléatoire": "#2F8F4E",
           "XGBoost": "#8BAF5A", "TempCNN": "#B3382C", "GRU": "#E2841E", "Transformer": "#8A3A6E",
           "AlphaEarth + kNN": "#A9BCE0", "AlphaEarth + logistique": "#6F8FD0", "AlphaEarth + SVM": "#33539E"}
LARGEUR = 6.3  # pouces : la largeur du texte dans le rapport
MOIS = [(0, "sept."), (3, "oct."), (6.1, "nov."), (9.1, "déc."), (12.2, "janv."), (15.3, "févr."), (18.2, "mars"),
        (21.3, "avr."), (24.3, "mai"), (27.4, "juin"), (30.4, "juil."), (33.5, "août")]


def regler():
    locale._override_localeconv["decimal_point"] = ","  # la virgule française, même si Windows est réglé en anglais
    mpl.rcParams["axes.formatter.use_locale"] = True
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "Tinos", "DejaVu Serif"],
        "font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10, "legend.fontsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8, "axes.titlelocation": "left",
        "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight", "figure.constrained_layout.use": True, "mathtext.fontset": "stix"})


def virgule(x, n=2):
    return f"{x:.{n}f}".replace(".", ",")


def enregistrer(fig, nom):
    dossier = cfg.RESULTATS / "figures" if hasattr(cfg, "RESULTATS") else cfg.TABLES.parent / "figures"
    dossier.mkdir(parents=True, exist_ok=True)
    fig.savefig(dossier / f"{nom}.png")
    plt.close(fig)


regler()
