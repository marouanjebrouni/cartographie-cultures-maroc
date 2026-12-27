"""Les modèles de machine learning et leurs réglages possibles."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

import config as cfg

ENTREES = {  # ce que voit chaque modèle
    "Naïf (NDVI moyen)": "ndvi", "Régression logistique": "s1s2", "SVM": "s1s2", "Forêt aléatoire": "s1s2", "XGBoost": "s1s2",
    "AlphaEarth + kNN": "aef", "AlphaEarth + logistique": "aef", "AlphaEarth + SVM": "aef",
}


def proposer(essai, nom):
    """Optuna choisit une combinaison de réglages dans ces intervalles."""
    g = {"poids": essai.suggest_float("poids", 0, 1)}  # 0 : toutes les parcelles pèsent pareil ; 1 : toutes les cultures pèsent pareil
    if nom == "Régression logistique" or nom == "AlphaEarth + logistique":
        g["C"] = essai.suggest_float("C", 1e-4, 1e2, log=True)
    elif nom in ("SVM", "AlphaEarth + SVM"):
        g["C"] = essai.suggest_float("C", 0.1, 300, log=True)
        g["gamma"] = essai.suggest_float("gamma", 1e-5, 1e-1, log=True)
    elif nom == "Forêt aléatoire":
        # Part des 614 colonnes proposée à chaque nœud : de 6 à 61. La règle habituelle (racine carrée) donne 25.
        g["max_features"] = essai.suggest_float("max_features", 0.01, 0.10, log=True)
        g["min_samples_leaf"] = essai.suggest_int("min_samples_leaf", 1, 10)
    elif nom == "XGBoost":
        g |= dict(n_estimators=essai.suggest_int("n_estimators", 150, 600, step=50), max_depth=essai.suggest_int("max_depth", 3, 8),
                  learning_rate=essai.suggest_float("learning_rate", 0.03, 0.3, log=True),
                  subsample=essai.suggest_float("subsample", 0.5, 1), colsample_bytree=essai.suggest_float("colsample_bytree", 0.05, 0.6, log=True),
                  min_child_weight=essai.suggest_float("min_child_weight", 0.5, 10, log=True))
    elif nom == "AlphaEarth + kNN":
        g["n_neighbors"] = essai.suggest_int("n_neighbors", 1, 40, log=True)
    return g


def poids_parcelles(y, force):
    """Une culture rare compte plus. force = 0 : pas de correction, 1 : correction complète."""
    noms, rang, n = np.unique(y, return_inverse=True, return_counts=True)
    return ((len(y) / (len(noms) * n)) ** force)[rang]


class Modele:
    def __init__(self, nom, reglages, graine=0):
        self.nom, self.g, self.graine = nom, dict(reglages), graine
        self.force = self.g.pop("poids", 0)

    def fit(self, x, y):
        g, s = self.g, self.graine
        w = poids_parcelles(y, self.force)
        self.noms, rang = np.unique(y, return_inverse=True)
        if self.nom == "Naïf (NDVI moyen)":
            self.m = NearestCentroid().fit(x, rang)
        elif "logistique" in self.nom:
            self.m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, **g)).fit(x, rang, logisticregression__sample_weight=w)
        elif "SVM" in self.nom:
            self.m = make_pipeline(StandardScaler(), SVC(cache_size=800, random_state=s, **g)).fit(x, rang, svc__sample_weight=w)
        elif "kNN" in self.nom:
            self.m = KNeighborsClassifier(metric="cosine", weights="distance", **g).fit(x, rang)
        elif self.nom == "Forêt aléatoire":
            self.m = RandomForestClassifier(300, n_jobs=-1, random_state=s, **g).fit(x, rang, sample_weight=w)
        elif self.nom == "XGBoost":
            self.m = XGBClassifier(tree_method="hist", max_bin=128, n_jobs=-1, random_state=s, **g).fit(x, rang, sample_weight=w)
        return self

    def predict(self, x):
        return self.noms[self.m.predict(x)]

    def predict_proba(self, x):
        return self.m.predict_proba(x)


def entree(j, nom):
    quoi = ENTREES[nom]
    if quoi == "ndvi":
        return j.optique[:, :, 10]
    return j.tableau(("aef",)) if quoi == "aef" else j.tableau(("optique", "radar"))
