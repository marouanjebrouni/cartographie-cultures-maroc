"""Notes, intervalles de confiance et comparaison statistique des modèles."""
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score

MINIMUM = 30  # une culture présente dans moins de 30 parcelles du test n'a pas de note fiable


def classes_notees(vrai, classes):
    return [c for c in classes if (vrai == c).sum() >= MINIMUM]


def notes(vrai, prevu, classes):
    lab = classes_notees(vrai, classes)
    return dict(parcelles=len(vrai), classes_notees=len(lab), exactitude=float((vrai == prevu).mean()),
                f1_macro=float(f1_score(vrai, prevu, labels=lab, average="macro", zero_division=0)))


def intervalle(vrai, previsions, blocs, classes, tirages=1000, graine=42):
    """Bootstrap par bloc de 5 km : deux parcelles voisines ne comptent pas comme deux preuves indépendantes.
    « previsions » contient une colonne par graine : à chaque tirage, on prend la note moyenne des graines, comme dans les tableaux."""
    previsions = np.asarray(previsions).reshape(len(vrai), -1)
    lab = classes_notees(vrai, classes)
    # Par bloc, on compte une fois pour toutes les bonnes réponses, les parcelles relevées et les parcelles annoncées de
    # chaque culture. Refaire la note mille fois ne demande alors que des additions.
    noms, rang = np.unique(blocs, return_inverse=True)
    compter = lambda ici: np.bincount(rang, ici, len(noms))
    par_graine = lambda f: np.stack([np.stack([compter(f(p, c)) for c in lab], 1) for p in previsions.T])
    justes = par_graine(lambda p, c: (vrai == c) & (p == c))
    total = par_graine(lambda p, c: (vrai == c).astype(int) + (p == c))
    bonnes, nombre = np.stack([compter(vrai == p) for p in previsions.T]), compter(np.ones(len(vrai)))
    rng, f1, exact = np.random.default_rng(graine), [], []
    for _ in range(tirages):
        i = rng.integers(0, len(noms), len(noms))
        f1.append(np.mean(2 * justes[:, i].sum(1) / np.maximum(total[:, i].sum(1), 1)))
        exact.append(np.mean(bonnes[:, i].sum(1) / nombre[i].sum()))
    q = lambda v: [float(a) for a in np.percentile(v, [2.5, 97.5])]
    return dict(f1_bas=q(f1)[0], f1_haut=q(f1)[1], exact_bas=q(exact)[0], exact_haut=q(exact)[1])


def mcnemar(vrai, a, b):
    """Test de McNemar exact : les deux modèles se trompent-ils aussi souvent l'un que l'autre ?"""
    a_seul = int(((a == vrai) & (b != vrai)).sum())
    b_seul = int(((b == vrai) & (a != vrai)).sum())
    if a_seul + b_seul == 0:
        return dict(a_seul=0, b_seul=0, p_valeur=1.0)
    return dict(a_seul=a_seul, b_seul=b_seul, p_valeur=float(binomtest(a_seul, a_seul + b_seul, 0.5).pvalue))


def par_classe(vrai, previsions, classes):
    """Rappel, précision et F1 de chaque culture. Avec plusieurs graines, leurs réponses sont mises bout à bout."""
    previsions = np.asarray(previsions).reshape(len(vrai), -1)
    k = previsions.shape[1]
    y, p = np.repeat(vrai, k), previsions.reshape(-1)
    lignes = []
    for c in classes:
        vp = ((y == c) & (p == c)).sum()
        n, m = (y == c).sum(), (p == c).sum()
        lignes.append(dict(culture=c, parcelles=int(n) // k, rappel=vp / n if n else np.nan, precision=vp / m if m else np.nan,
                           f1=2 * vp / (n + m) if n + m else np.nan))
    return pd.DataFrame(lignes)
