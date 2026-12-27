"""Étape 17 - Figures de l'état de l'art et des méthodes. Chaque figure vient des données du projet, jamais d'un dessin à main levée.

    python code/17_figures_methode.py            toutes
    python code/17_figures_methode.py courbes    une seule
"""
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import config as cfg
from jeu import charger, combler, examens, radar
from outils import lire_gpkg
from style import COULEURS, LARGEUR, MOIS, enregistrer, virgule

warnings.filterwarnings("ignore")
ORDRE = ["Blé", "Luzerne", "Betterave", "Pomme de terre", "Maïs", "Olivier", "Agrumes", "Non cultivé", "Autres"]
REGIONS = ["Doukkala", "Tadla", "Haouz", "Settat", "Souss", "Gharb"]


def mois(ax, fin=30, pas=2):
    m = [(t, n) for t, n in MOIS if t < fin - 0.5][::pas]
    ax.set_xticks([t for t, _ in m], [n for _, n in m])
    ax.set_xlim(-0.5, fin - 0.5)


def courbes():
    """NDVI de chaque culture : la moitié des parcelles dans la bande foncée, 80 % dans la bande claire."""
    j = charger("hiver")
    fig, axes = plt.subplots(3, 3, figsize=(LARGEUR, 5.4), sharex=True, sharey=True)
    for ax, c in zip(axes.flat, ORDRE):
        v = j.optique[j.y == c][:, :, 10]
        q = np.percentile(v, [10, 25, 50, 75, 90], axis=0)
        t = np.arange(30)
        ax.fill_between(t, q[0], q[4], color=COULEURS[c], alpha=0.22, lw=0)
        ax.fill_between(t, q[1], q[3], color=COULEURS[c], alpha=0.45, lw=0)
        ax.plot(t, q[2], color="#1b1b1b", lw=1.5)
        ax.set_title(f"{c} ({len(v)})")
        mois(ax, pas=3)
        ax.set_ylim(0, 1)
        ax.set_yticks([0, 0.5, 1])
    for ax in axes[:, 0]:
        ax.set_ylabel("NDVI")
    enregistrer(fig, "m01_courbes_ndvi")


def bandes():
    """Réflectance des dix bandes mi-mars, campagne 2024, régions Tadla et Haouz : là où presque toutes les cultures existent."""
    j = charger("hiver")
    k = j.p.region.isin(["Tadla", "Haouz"]).to_numpy() & (j.p.campagne == 2024).to_numpy()
    longueur = [492, 560, 665, 704, 740, 783, 833, 865, 1610, 2190]
    fig, ax = plt.subplots(figsize=(LARGEUR, 3.1))
    fin = []
    for c, s in zip(["Blé", "Luzerne", "Betterave", "Olivier", "Agrumes", "Non cultivé"], ["-", "--", ":", "-.", "-", "--"]):
        v = np.median(j.optique[k & (j.y == c)][:, 19, :10], 0) * 100
        ax.plot(range(10), v, s, color=COULEURS[c], marker="o", ms=3.5, lw=1.7, label=c)
    ax.set_xticks(range(10), [f"{b}\n{n} nm" for b, n in zip(cfg.BANDES_S2, longueur)], fontsize=8)
    ax.set_ylabel("Réflectance (%)")
    ax.legend(ncols=3, loc="upper left")
    ax.set_ylim(0, 62)
    enregistrer(fig, "m02_reflectance_bandes")


def ondes():
    """Le radar voit la structure : la betterave et le blé ne renvoient pas l'onde de la même façon."""
    j = charger("hiver")
    k = (j.p.region == "Tadla").to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(LARGEUR, 2.9), sharex=True)
    for ax, b, n in zip(axes, (0, 1), ("VV", "VH")):
        for c, s in zip(["Blé", "Luzerne", "Betterave", "Olivier"], ["-", "--", ":", "-."]):
            ax.plot(np.median(j.radar[k & (j.y == c)][:, :, b], 0), s, color=COULEURS[c], lw=1.9, label=c)
        ax.set_title(f"Polarisation {n}")
        mois(ax, pas=2)
    axes[0].set_ylabel("Rétrodiffusion (dB)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=4)
    enregistrer(fig, "m03_radar")


def convolution():
    """Un vrai filtre appris par le TempCNN, posé sur une vraie parcelle de blé."""
    import torch
    j = charger("hiver")
    x = j.cube()
    e = torch.load(cfg.MODELES / "tempcnn_final.pt")
    # La parcelle la plus ordinaire : celle dont la courbe de NDVI est la plus proche de la médiane des blés du Tadla
    ble = np.flatnonzero((j.y == "Blé") & (j.p.region == "Tadla").to_numpy())
    i = ble[np.abs(x[ble][:, :, 10] - np.median(x[ble][:, :, 10], 0)).mean(1).argmin()]
    z = (x[i] - e["moyenne"].numpy()) / e["ecart"].numpy()
    w, b = e["reseaux.0.corps.0.weight"].numpy(), e["reseaux.0.corps.0.bias"].numpy()
    n = w.shape[2] // 2
    bord = np.pad(z, ((n, n), (0, 0)))
    sortie = np.array([[(w[f] * bord[t:t + 2 * n + 1].T).sum() + b[f] for t in range(30)] for f in range(len(w))])
    # Le filtre qui s'allume le plus nettement à une seule période, loin des bords : le plus parlant à montrer
    r = np.maximum(sortie, 0)
    net = r.max(1) / (r.mean(1) + 0.3)
    f = int(np.argmax(np.where((r.argmax(1) >= 6) & (r.argmax(1) <= 25), net, 0)))
    fig, axes = plt.subplots(2, 1, figsize=(LARGEUR, 3.6), sharex=True, height_ratios=[1.2, 1])
    pic = int(sortie[f].argmax())
    axes[0].plot(x[i][:, 10], color=COULEURS["Blé"], lw=2, marker="o", ms=3.5)
    axes[0].axvspan(pic - n - 0.4, pic + n + 0.4, color="#1F6F78", alpha=0.16, lw=0)
    axes[0].set_ylabel("NDVI")
    axes[0].set_ylim(0, 1)
    axes[0].set_title("Une parcelle de blé du Tadla et la fenêtre de 70 jours regardée par le filtre")
    axes[1].bar(range(30), r[f], color="#1F6F78", width=0.72)
    axes[1].set_ylabel("Réponse du filtre")
    axes[1].set_title(f"Réponse du filtre n° {f + 1} à chaque période : la plus forte est la {pic + 1}e")
    mois(axes[1], pas=1)
    enregistrer(fig, "m04_convolution")


def protocoles():
    """Études marocaines : le chiffre annoncé dépend d'abord de la façon de séparer apprentissage et test."""
    t = [("Saad El Imanni, 2022 (Tadla, 7 cultures)", 95.02, "tirage au hasard"), ("Alami Machichi, 2022 (Gharb, 4 céréales)", 95, "tirage au hasard"),
         ("El Atiq, 2026 (Tadla, agrumes ou non)", 95.73, "tirage au hasard"), ("El Atiq, 2026 (même étude)", 83.90, "parcelles entières cachées"),
         ("Moumni et Lahrouni, 2021 (Haouz, 6 classes)", 88.9, "tirage au hasard"), ("Elbarz, 2026 (Maroc, 3 classes)", 87.17, "régions cachées"),
         ("Benzhair, 2026 (Haouz, 6 cultures)", 81, "tirage au hasard")]
    couleur = {"tirage au hasard": "#C7A24A", "parcelles entières cachées": "#1F6F78", "régions cachées": "#B3382C"}
    forme = {"tirage au hasard": "o", "parcelles entières cachées": "s", "régions cachées": "D"}
    t = sorted(t, key=lambda a: a[1])
    fig, ax = plt.subplots(figsize=(LARGEUR, 2.9))
    for i, (n, v, g) in enumerate(t):
        ax.plot([70, v], [i, i], color="#d5d5d5", lw=1, zorder=0)
        ax.plot(v, i, forme[g], color=couleur[g], ms=8)
        ax.text(v + 0.9, i, virgule(v, 0 if v == int(v) else 1), va="center", fontsize=9)
    ax.set_yticks(range(len(t)), [a[0] for a in t])
    ax.set_xlim(70, 101)
    ax.set_xlabel("Exactitude annoncée (%)")
    fig.legend(handles=[Line2D([], [], marker=forme[g], ls="", color=couleur[g], ms=7, label=g) for g in couleur], loc="outside lower center", ncols=3)
    enregistrer(fig, "m05_protocoles_maroc")


def effectifs():
    j = charger("hiver")
    q = charger("ete")
    t = pd.concat([pd.crosstab([j.p.region, j.p.campagne], j.y), pd.crosstab([q.p.region, q.p.campagne], q.y)]).fillna(0)
    t.index = [f"{r} {c - 1}-{c % 100}" for r, c in t.index]
    ordre = ORDRE[:-2] + ["Arachide et pois", "Canne à sucre", "Avocatier", "Non cultivé", "Autres"]
    fig, ax = plt.subplots(figsize=(LARGEUR, 3.4))
    g = np.zeros(len(t))
    for c in ordre:
        ax.barh(t.index, t[c], left=g, color=COULEURS[c], edgecolor="white", lw=0.6, label=c)
        for i, v in enumerate(t[c]):
            if v >= 210:
                ax.text(g[i] + v / 2, i, int(v), ha="center", va="center", fontsize=8, color="white" if c not in ("Non cultivé", "Blé", "Pomme de terre", "Arachide et pois") else "#1b1b1b")
        g += t[c].to_numpy()
    for i, v in enumerate(g):
        ax.text(v + 25, i, int(v), va="center", fontsize=9, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlabel("Nombre de parcelles")
    ax.set_xlim(0, g.max() * 1.1)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=4)
    enregistrer(fig, "m06_effectifs")


def sol_nu():
    """Une parcelle notée « sol nu » en décembre peut être verte en février : l'étiquette ne dit rien de la culture."""
    p = lire_gpkg(cfg.TRAITE / "parcelles_modele.gpkg")
    z = np.load(cfg.TRAITE / "series.npz")
    rang = pd.Series(np.arange(len(z["num"])), index=z["num"]).loc[p.num].to_numpy()
    s = combler(z["s2"][rang], 0, 39)
    v = (s[:, :, 6] - s[:, :, 2]) / (s[:, :, 6] + s[:, :, 2] + 1e-6)
    nu = p.culture.isin(["Sol nu", "Adventices"]).to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(LARGEUR, 2.8), sharey=True)
    for ax, k, t, c in ((axes[0], nu & (p.usage == "oui").to_numpy(), "Gardées : restent nues ou presque", "#8a7f68"),
                        (axes[1], nu & (p.usage == "non").to_numpy(), "Retirées : verdissent après le relevé", "#B3382C")):
        rng = np.random.default_rng(1)
        for i in rng.permutation(np.flatnonzero(k))[:60]:
            ax.plot(v[i], color=c, lw=0.6, alpha=0.35)
        ax.plot(np.median(v[k], 0), color="#1b1b1b", lw=2.2)
        ax.set_title(f"{t} ({k.sum()})", fontsize=9.5)
        mois(ax, 39, 3)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("NDVI")
    enregistrer(fig, "m07_sol_nu")


def serie():
    """De la mesure brute à la série donnée au modèle, sur une parcelle où les nuages ont fait des trous."""
    j = charger("hiver")
    z = np.load(cfg.TRAITE / "series.npz")
    rang = pd.Series(np.arange(len(z["num"])), index=z["num"]).loc[j.p.num].to_numpy()
    b = z["s2"][rang][:, :30]
    trous = np.isnan(b[:, :, 6]).sum(1)
    k = np.flatnonzero((j.y == "Betterave") & (trous >= min(5, np.sort(trous[j.y == "Betterave"])[-20])))
    k = k[np.argmax(j.optique[k, :, 10].max(1))]
    brut = (b[k, :, 6] - b[k, :, 2]) / (b[k, :, 6] + b[k, :, 2])
    vu = ~np.isnan(brut)
    comble = np.interp(np.arange(30), np.flatnonzero(vu), brut[vu])
    fig, ax = plt.subplots(figsize=(LARGEUR, 2.7))
    for t in np.flatnonzero(~vu):
        ax.axvspan(t - 0.5, t + 0.5, color="#e3e6e8", lw=0)
    ax.plot(comble, "--", color="#9a9a9a", lw=1.3, label="trous comblés en ligne droite")
    ax.plot(j.optique[k, :, 10], color=COULEURS["Betterave"], lw=2.4, label="série lissée, donnée au modèle")
    ax.plot(np.flatnonzero(vu), brut[vu], "o", color="#1b1b1b", ms=4.5, label="mesure réelle (médiane de 10 jours)")
    h, l = ax.get_legend_handles_labels()
    ax.legend(h + [Patch(color="#e3e6e8")], l + ["aucune image claire"], fontsize=8.5)
    ax.set_ylabel("NDVI")
    ax.set_ylim(0, 1)
    mois(ax, pas=1)
    enregistrer(fig, "m08_serie_comblee")


def nuages():
    """Part des parcelles sans image claire, période par période."""
    p = lire_gpkg(cfg.TRAITE / "parcelles_modele.gpkg")
    z = np.load(cfg.TRAITE / "series.npz")
    rang = pd.Series(np.arange(len(z["num"])), index=z["num"]).loc[p.num].to_numpy()
    vide = np.isnan(z["s2"][rang][:, :, 6])
    g = p.groupby(["region", "campagne"], sort=True).indices
    m = np.array([100 * vide[i].mean(0) for i in g.values()])
    fig, ax = plt.subplots(figsize=(LARGEUR, 2.5))
    im = ax.imshow(m, aspect="auto", cmap="Greys", vmin=0, vmax=100)
    ax.set_yticks(range(len(g)), [f"{r} {c - 1}-{c % 100}" for r, c in g])
    ax.set_xticks([t for t, _ in MOIS], [n for _, n in MOIS], fontsize=8)
    ax.spines[:].set_visible(False)
    fig.colorbar(im, ax=ax, label="Parcelles sans image\nclaire (%)", pad=0.02, ticks=[0, 50, 100])
    enregistrer(fig, "m09_trous_nuages")


def decoupages():
    """Les quatre examens vus sur la carte : en rouge, ce que le modèle ne voit jamais pendant l'apprentissage."""
    j = charger("hiver")
    ex = examens(j)
    c = j.p.geometry.centroid
    x, y = c.x.to_numpy() / 1000, c.y.to_numpy() / 1000
    d = (j.p.region == "Doukkala").to_numpy()
    zoom = d & (j.p.campagne == 2024).to_numpy()
    fig, axes = plt.subplots(2, 2, figsize=(LARGEUR, 6))
    cas = [("A. Parcelles au hasard (Doukkala)", ex["A"][0], zoom), ("B. Blocs de 5 km (Doukkala)", ex["B"][0], zoom),
           ("C. Région jamais vue (Tadla)", ex["C Tadla"][0], np.ones(len(x), bool)), ("D. Année jamais vue (Doukkala)", ex["D"][0], d)]
    for ax, (t, (a, b), z) in zip(axes.flat, cas):
        for k, col, s, l in ((a, "#8aa0a8", 3, "apprentissage"), (b, "#B3382C", 5, "examen")):
            k = k[z[k]]
            ax.scatter(x[k], y[k], s=s, color=col, lw=0, label=l, rasterized=True)
        ax.set_title(t)
        ax.set_aspect("equal", "datalim")
        ax.tick_params(labelsize=8)
    for ax in axes[1]:
        ax.set_xlabel("X, UTM 29 N (km)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Y, UTM 29 N (km)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=2, markerscale=2.5)
    enregistrer(fig, "m10_quatre_examens")


def tailles():
    j = charger("hiver")
    fig, ax = plt.subplots(figsize=(LARGEUR, 2.6))
    bornes = np.logspace(np.log10(0.05), np.log10(50), 34)
    v = np.clip(j.p.ha, 0.05, 50)
    ax.hist(v, bornes, color="#8aa0a8", edgecolor="white", lw=0.6)
    ax.set_xscale("log")
    ax.set_xticks([0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 50], ["0,05", "0,1", "0,25", "0,5", "1", "2", "5", "10", "50"])
    ax.minorticks_off()
    m = j.p.ha.median()
    ax.axvline(m, color="#B3382C", lw=1.8)
    ax.text(m * 1.07, ax.get_ylim()[1] * 0.96, f"médiane : {virgule(m)} ha", color="#B3382C", va="top")
    ax.set_xlabel("Surface de la parcelle (ha, échelle logarithmique)")
    ax.set_ylabel("Parcelles")
    enregistrer(fig, "m11_tailles")


if __name__ == "__main__":
    toutes = dict(courbes=courbes, bandes=bandes, ondes=ondes, protocoles=protocoles, effectifs=effectifs, sol_nu=sol_nu, serie=serie, nuages=nuages,
                  decoupages=decoupages, tailles=tailles, convolution=convolution)
    for nom in sys.argv[1:] or toutes:
        toutes[nom]()
        print(nom, flush=True)
