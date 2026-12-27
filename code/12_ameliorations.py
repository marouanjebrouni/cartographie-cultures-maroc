"""Étape 12 - Trois tours d'amélioration pour les régions et les années jamais vues.

    python code/12_ameliorations.py tour1      apprendre de façon plus robuste
    python code/12_ameliorations.py tour2      s'adapter aux images de la région visée, sans aucune étiquette
    python code/12_ameliorations.py tour3      ajouter AlphaEarth, écarter les étiquettes suspectes
    python code/12_ameliorations.py final      la version choisie, passée une seule fois sur les vrais examens

Règle : on choisit sur trois transferts d'essai (Haouz, Settat, Souss). Pendant ce choix,
le Tadla et la campagne 2025 de Doukkala sont retirés partout, même de l'apprentissage.
"""
import json
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

import config as cfg
from evaluation import intervalle, notes
from jeu import charger, examens
from modeles_dl import Reseau
from modeles_ml import Modele, entree

torch.set_num_threads(1)
lire = lambda nom: json.loads((cfg.TABLES / nom).read_text(encoding="utf-8"))
G_CNN = lire("reglages_tempcnn_hiver.json")["TempCNN"]["reglages"]
G_SVM = lire("reglages_ml_hiver.json")["SVM"]["reglages"]


# ---------- Tour 1 : fabriquer des saisons différentes pendant l'apprentissage ----------
def deformer(lx, rng, etirement):
    """Étire ou resserre le calendrier de chaque parcelle : une saison chaude va plus vite."""
    n, t, _ = lx.shape
    vitesse = torch.from_numpy(rng.uniform(1 - etirement, 1 + etirement, (n, 1)).astype("float32"))
    centre = torch.from_numpy(rng.uniform(0, t - 1, (n, 1)).astype("float32"))
    ou = ((torch.arange(t).float()[None] - centre) * vitesse + centre).clamp(0, t - 1)
    bas = ou.floor().long().clamp(max=t - 2)
    part = (ou - bas).unsqueeze(-1)
    ligne = torch.arange(n)[:, None]
    return (1 - part) * lx[ligne, bas] + part * lx[ligne, bas + 1]


def variete(etirement=0.0, gain=0.0, masque=0.0):
    """Trois sources de variété, appliquées à chaque lot. Tout à zéro : on retrouve le TempCNN de l'étape 9."""
    def f(lx, rng):
        n, _, c = lx.shape
        if etirement:
            lx = deformer(lx, rng, etirement)
        if gain:  # un sol ou un capteur un peu différent : chaque bande est décalée
            lx = lx + torch.from_numpy(rng.normal(0, gain, (n, 1, c)).astype("float32"))
        if masque:  # une bande sur dix est cachée : le réseau ne peut pas compter sur une seule
            lx = lx * torch.from_numpy((rng.random((n, 1, c)) > masque).astype("float32"))
        return lx
    return f


def moyenne_modeles(j, a, t, graine, g_cnn=None, varier=None):
    """Moyenne des probabilités de deux modèles qui se trompent différemment."""
    x, z = j.cube(), entree(j, "SVM")
    r = Reseau("TempCNN", g_cnn or G_CNN, graine, varier).fit(x[a], j.y[a])
    s = Modele("SVM", G_SVM, graine).fit(z[a], j.y[a])
    d = s.m.decision_function(z[t])
    e = np.exp(d - d.max(1, keepdims=True))
    assert (r.noms == s.noms).all()
    return r.noms, (r.predict_proba(x[t]) + e / e.sum(1, keepdims=True)) / 2


# ---------- Tour 2 : utiliser les images de la région visée, jamais ses étiquettes ----------
def recentrer(x, groupe):
    """Chaque région-campagne est ramenée à une moyenne de 0 et un écart de 1, bande par bande."""
    x = x.copy()
    for g in np.unique(groupe):
        k = groupe == g
        x[k] = (x[k] - x[k].mean((0, 1))) / (x[k].std((0, 1)) + 1e-6)
    return x


def adapter_bn(r, x, passages=3):
    """AdaBN : les couches BatchNorm recalculent leurs moyennes sur les images de la région visée."""
    for m in r.r.modules():
        if isinstance(m, nn.BatchNorm1d):
            m.reset_running_stats()
            m.momentum = None
            m.train()
    xt = torch.from_numpy(((x - r.moyenne) / r.ecart).astype("float32"))
    with torch.no_grad():
        for _ in range(passages):
            for i in torch.randperm(len(xt), generator=torch.Generator().manual_seed(0)).split(256):
                if len(i) > 1:
                    r.r(xt[i])
    r.r.eval()
    return r


def meilleur_decalage(r, x, largeur=3):
    """De combien de périodes faut-il avancer ou retarder la région visée ? On garde le décalage
    où le réseau est le plus sûr de lui (entropie la plus basse), sans regarder aucune étiquette."""
    note = {}
    for d in range(-largeur, largeur + 1):
        p = r.predict_proba(glisser(x, d))
        note[d] = float(-(p * np.log(p + 1e-9)).sum(1).mean())
    return min(note, key=note.get), note


def glisser(x, d):
    ou = np.clip(np.arange(x.shape[1]) + d, 0, x.shape[1] - 1)
    return x[:, ou]


def auto_etiquettes(fabrique, x, y, a, t, tours=2, part=0.5):
    """Le réseau étiquette lui-même les parcelles dont il est le plus sûr, puis réapprend avec."""
    r = fabrique().fit(x[a], y[a])
    for _ in range(tours):
        p = r.predict_proba(x[t])
        devine, sur = r.noms[p.argmax(1)], p.max(1)
        garde = np.zeros(len(t), bool)
        for c in np.unique(devine):  # la moitié la plus sûre DANS chaque culture, sinon les faciles gagnent tout
            k = np.flatnonzero(devine == c)
            garde[k[sur[k] >= np.quantile(sur[k], 1 - part)]] = True
        r = fabrique().fit(np.concatenate([x[a], x[t[garde]]]), np.concatenate([y[a], devine[garde]]))
    return r


# ---------- Tour 3 : une autre source d'images, et des étiquettes plus propres ----------
def reglages_aef(j):
    """Mêmes règles qu'à l'étape 8 : 25 essais Optuna sur les blocs de réglage."""
    import importlib
    f = cfg.TABLES / "reglages_aef_svm_hiver.json"
    if not f.exists():
        g, v = importlib.import_module("08_machine_learning").regler(j, "AlphaEarth + SVM", entree(j, "AlphaEarth + SVM"))
        f.write_text(json.dumps(dict(reglages=g, f1_reglage=v), indent=2), encoding="utf-8")
    return json.loads(f.read_text(encoding="utf-8"))["reglages"]


def probabilites_svm(m, x):
    """Le SVM ne donne pas de probabilités : on transforme ses distances avec la fonction softmax."""
    d = m.m.decision_function(x)
    e = np.exp(d - d.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def suspectes(j, x, a, graine, seuil=0.9):
    """Parcelles d'apprentissage dont l'étiquette est contredite avec force par un modèle qui ne les a pas vues."""
    from sklearn.model_selection import GroupKFold
    mauvais = np.zeros(len(a), bool)
    for b, t in GroupKFold(3).split(a, groups=j.p.bloc.to_numpy()[a]):
        r = Reseau("TempCNN", G_CNN, graine).fit(x[a[b]], j.y[a[b]])
        p = r.predict_proba(x[a[t]])
        mauvais[t] = (p.max(1) > seuil) & (r.noms[p.argmax(1)] != j.y[a[t]])
    return a[~mauvais]


# ---------- Outils ----------
def reponses(noms, proba):
    return noms[proba.argmax(1)].astype(str)


def essais(j):
    """Les trois transferts d'essai, sans Tadla ni Doukkala 2025."""
    permis = ~((j.p.region == "Tadla") | ((j.p.region == "Doukkala") & (j.p.campagne == 2025))).to_numpy()
    return {k: [(a[permis[a]], t) for a, t in examens(j)[k]] for k in ("C Haouz", "C Settat", "C Souss")}


def lancer(nom_fichier, variantes, examens_, j, graines=(0, 1, 2)):
    # Une variante déjà calculée n'est pas refaite : on peut arrêter et relancer sans rien perdre.
    # Pour tout recalculer, efface les deux fichiers amelioration_*.csv.
    sortie, sortie_votes = cfg.TABLES / f"{nom_fichier}.csv", cfg.TABLES / f"{nom_fichier}_previsions.csv"
    lignes = pd.read_csv(sortie).to_dict("records") if sortie.exists() else []
    votes = [pd.read_csv(sortie_votes)] if sortie_votes.exists() else []
    faites = {l["variante"] for l in lignes}
    for nom, f in variantes.items():
        if nom in faites:
            continue
        t0 = time.time()
        for examen, tours in examens_.items():
            for g in graines:
                prevu = np.full(len(j.y), "", object)
                for a, t in tours:
                    prevu[t] = f(a, t, g)
                k = prevu != ""
                lignes.append(dict(variante=nom, examen=examen, graine=g, **notes(j.y[k], prevu[k].astype(str), j.classes)))
                votes.append(pd.DataFrame(dict(num=j.p.num[k], variante=nom, examen=examen, graine=g, vrai=j.y[k], prevu=prevu[k])))
        d = pd.DataFrame(lignes)
        d.to_csv(sortie, index=False)
        pd.concat(votes).to_csv(sortie_votes, index=False)
        r = d[d.variante == nom].groupby("examen", sort=False).f1_macro.mean()
        print(f"{nom:<44} {r.mean():.3f} | " + " | ".join(f"{e} {v:.3f}" for e, v in r.items()) + f" | {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    j = charger("hiver")
    x = j.cube()
    groupe = (j.p.region + j.p.campagne.astype(str)).to_numpy(str)
    demande = sys.argv[1:] or ["tour1", "tour2", "tour3", "final"]

    def cnn(g_cnn=None, entree_=None, varier=None):
        z = x if entree_ is None else entree_
        def f(a, t, g):
            r = Reseau("TempCNN", g_cnn or G_CNN, g, varier).fit(z[a], j.y[a])
            return reponses(r.noms, r.predict_proba(z[t]))
        return f

    def adabn(a, t, g):
        r = adapter_bn(Reseau("TempCNN", G_CNN, g).fit(x[a], j.y[a]), x[t])
        return reponses(r.noms, r.predict_proba(x[t]))

    def decalage(a, t, g):
        r = Reseau("TempCNN", G_CNN, g).fit(x[a], j.y[a])
        d, _ = meilleur_decalage(r, x[t])
        return reponses(r.noms, r.predict_proba(glisser(x[t], d)))

    def auto(z):
        def f(a, t, g):
            r = auto_etiquettes(lambda: Reseau("TempCNN", G_CNN, g), z, j.y, a, t)
            return reponses(r.noms, r.predict_proba(z[t]))
        return f

    def tour1():
        return {"1. décalage jusqu'à 40 jours": cnn({**G_CNN, "decalage": 4}),
                "2. calendrier étiré de 20 %": cnn(varier=variete(etirement=0.2)),
                "3. bandes décalées (gain 0,3)": cnn(varier=variete(gain=0.3)),
                "4. une bande sur dix cachée": cnn(varier=variete(masque=0.1)),
                "5. 2 + 3 + 4 ensemble": cnn(varier=variete(0.2, 0.3, 0.1)),
                "6. indices et radar, sans les bandes": cnn(entree_=x[:, :, 10:]),
                "7. réseau plus simple (abandon 0,5)": cnn({**G_CNN, "abandon": 0.5}),
                "8. TempCNN + SVM": lambda a, t, g: reponses(*moyenne_modeles(j, a, t, g)),
                "9. TempCNN (5) + SVM": lambda a, t, g: reponses(*moyenne_modeles(j, a, t, g, varier=variete(0.2, 0.3, 0.1)))}

    def tour2():
        xr = recentrer(x, groupe)
        return {"1. chaque région recentrée": cnn(entree_=xr), "2. AdaBN": adabn, "3. calendrier recalé sur la confiance": decalage,
                "4. auto-étiquetage": auto(x), "5. 1 + 4": auto(xr)}

    def tour3():
        z, g_aef = entree(j, "AlphaEarth + SVM"), reglages_aef(j)

        def aef(a, t, g):
            return Modele("AlphaEarth + SVM", g_aef, g).fit(z[a], j.y[a]).predict(z[t]).astype(str)

        def deux(a, t, g):
            r, m = Reseau("TempCNN", G_CNN, g).fit(x[a], j.y[a]), Modele("AlphaEarth + SVM", g_aef, g).fit(z[a], j.y[a])
            return reponses(r.noms, r.predict_proba(x[t]) + probabilites_svm(m, z[t]))

        def propre(a, t, g):
            a = suspectes(j, x, a, g)
            r = Reseau("TempCNN", G_CNN, g).fit(x[a], j.y[a])
            return reponses(r.noms, r.predict_proba(x[t]))

        def gru_et_cnn(a, t, g):
            g_gru = lire("reglages_gru_hiver.json")["GRU"]["reglages"]
            r, m = Reseau("TempCNN", G_CNN, g).fit(x[a], j.y[a]), Reseau("GRU", g_gru, g).fit(x[a], j.y[a])
            return reponses(r.noms, r.predict_proba(x[t]) + m.predict_proba(x[t]))
        return {"1. AlphaEarth + SVM seul": aef, "2. TempCNN + AlphaEarth": deux, "3. sans les étiquettes suspectes": propre, "4. TempCNN + GRU": gru_et_cnn}

    tours = dict(tour1=tour1, tour2=tour2, tour3=tour3)
    depart = "0. TempCNN de l'étape 9"
    for nom, variantes in tours.items():
        if nom in demande:
            print(f"--- {nom}", flush=True)
            lancer(f"amelioration_{nom}", {depart: cnn(), **variantes()}, essais(j), j)

    if "final" in demande:
        # La meilleure moyenne sur les trois transferts d'essai, tous tours confondus. Le choix est fait ici, avant de lancer les examens.
        notes_ = pd.concat([pd.read_csv(cfg.TABLES / f"amelioration_{t}.csv").assign(tour=t) for t in tours if (cfg.TABLES / f"amelioration_{t}.csv").exists()])
        moyenne = notes_.groupby(["tour", "variante"]).f1_macro.mean()
        tour, choisie = moyenne.idxmax()
        print(f"variante choisie : {choisie} ({tour}), {moyenne.max():.3f} contre {moyenne.xs(depart, level=1).iloc[0]:.3f} au départ", flush=True)
        ex = examens(j)
        lancer("amelioration_final", {depart: cnn(), choisie: tours[tour]()[choisie]} if choisie != depart else {depart: cnn()},
               {k: ex[k] for k in ("C Tadla", "C Doukkala", "D", "D bis")}, j)
