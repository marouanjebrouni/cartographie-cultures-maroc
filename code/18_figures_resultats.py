"""Étape 18 - Figures des résultats. Elles relisent les tableaux de resultats/tables : aucun chiffre n'est tapé à la main.

    python code/18_figures_resultats.py            toutes celles dont les tableaux existent
    python code/18_figures_resultats.py modeles    une seule
"""
import json
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch, Rectangle
from sklearn.metrics import confusion_matrix

import config as cfg
from evaluation import classes_notees
from jeu import SAISONS, charger
from style import COULEURS, LARGEUR, MODELES, MOIS, enregistrer, virgule

warnings.filterwarnings("ignore")
T = cfg.TABLES
lire = lambda n: pd.read_csv(T / f"{n}.csv")
ORDRE = SAISONS["hiver"]["classes"]
COURT = {"Régression logistique": "Rég. logistique", "Naïf (NDVI moyen)": "Naïf (NDVI)"}
court = lambda n: COURT.get(n, n)


def modeles():
    c = lire("comparaison_hiver")
    fig, axes = plt.subplots(1, 2, figsize=(LARGEUR, 3.7), sharey=True)
    ordre = c[c.examen == "B"].sort_values("f1_macro").modele.tolist()
    for ax, e, t in zip(axes, "AB", ("Examen A : parcelles au hasard", "Examen B : blocs de 5 km cachés")):
        g = c[c.examen == e].set_index("modele").loc[ordre]
        for i, (m, l) in enumerate(g.iterrows()):
            ax.plot([l.f1_bas, l.f1_haut], [i, i], color=MODELES[m], lw=2)
            ax.plot(l.f1_macro, i, "o", color=MODELES[m], ms=6.5)
            ax.text(l.f1_haut + 0.012, i, virgule(l.f1_macro, 3), va="center", fontsize=8.5)
        ax.set_title(t)
        ax.set_xlim(0.4, 1.0)
        ax.set_xlabel("F1 macro")
        ax.grid(axis="x", color="#e6e6e6", lw=0.7)
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(ordre)), [court(m) for m in ordre])
    enregistrer(fig, "r01_modeles")


def transfert():
    """La même information que le tableau, en un coup d'œil : chaque colonne est un examen."""
    c = lire("comparaison_hiver").pivot(index="modele", columns="examen", values="f1_macro")
    ex = ["A", "B", "C Tadla", "C Souss", "C Haouz", "C Settat", "C Doukkala", "D bis", "D"]
    c = c.loc[c["B"].sort_values(ascending=False).index, ex]
    fig, ax = plt.subplots(figsize=(LARGEUR, 0.33 * len(c) + 1.1))
    im = ax.imshow(c, cmap="YlGnBu", vmin=0.3, vmax=0.95, aspect="auto")
    for i in range(c.shape[0]):
        for k in range(c.shape[1]):
            v = c.iat[i, k]
            ax.text(k, i, virgule(v), ha="center", va="center", fontsize=8.5, color="white" if v > 0.68 else "#1b1b1b", fontweight="bold" if v == c.iloc[:, k].max() else None)
    ax.set_xticks(range(len(ex)), [e.replace("C ", "C\n") if e.startswith("C ") else e for e in ex])
    ax.set_yticks(range(len(c)), [court(m) for m in c.index])
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    fig.colorbar(im, ax=ax, label="F1 macro", pad=0.02)
    enregistrer(fig, "r02_transfert")


def _confusion(examen, nom):
    v = lire("previsions_tempcnn_hiver")
    v = v[v.examen == examen]  # les trois graines ensemble, comme les scores et le texte du rapport
    graines = v.graine.nunique()
    lab = [c for c in ORDRE if (v.vrai == c).any() or (v.prevu == c).any()]
    m = confusion_matrix(v.vrai, v.prevu, labels=lab)
    m = m[[k for k, c in enumerate(lab) if (v.vrai == c).any()]]
    lignes = [c for c in lab if (v.vrai == c).any()]
    p = 100 * m / m.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(LARGEUR, 0.42 * len(lignes) + 1.3))
    ax.imshow(p, cmap="BuGn", vmin=0, vmax=100, aspect="auto")
    for i in range(m.shape[0]):
        for k in range(m.shape[1]):
            if m[i, k]:
                ax.text(k, i, f"{p[i, k]:.0f}" if p[i, k] >= 1 else "<1", ha="center", va="center", fontsize=9, color="white" if p[i, k] > 60 else "#1b1b1b")
    ax.set_xticks(range(len(lab)), [c.replace(" de ", " de\n").replace("Non ", "Non\n") for c in lab], fontsize=8.5)
    ax.set_yticks(range(len(lignes)), [f"{c} ({n // graines})" for c, n in zip(lignes, m.sum(1))])
    ax.set_xlabel("Culture annoncée")
    ax.set_ylabel("Culture relevée")
    ax.tick_params(length=0)
    enregistrer(fig, nom)


def confusions():
    _confusion("B", "r03_confusion_B")
    _confusion("C Tadla", "r04_confusion_tadla")
    _confusion("D bis", "r05_confusion_annee")


def cultures():
    n = lire("notes_par_culture_hiver")
    n = n[(n.modele == "TempCNN") & (n.parcelles >= 30)]
    ex = {"A": ("o", "#1F6F78", "A, au hasard"), "B": ("s", "#2F8F4E", "B, blocs cachés"), "C Tadla": ("D", "#E2641E", "C, Tadla jamais vu"), "D bis": ("X", "#B3382C", "D bis, autre campagne")}
    ordre = n[n.examen == "B"].sort_values("f1").culture.tolist()
    fig, ax = plt.subplots(figsize=(LARGEUR, 3.5))
    for i, c in enumerate(ordre):
        v = n[n.culture == c].set_index("examen").f1
        v = v[[e for e in ex if e in v]]
        ax.plot([v.min(), v.max()], [i, i], color="#d0d0d0", lw=1.5, zorder=0)
        for e in v.index:
            ax.plot(v[e], i, ex[e][0], color=ex[e][1], ms=7)
    ax.set_yticks(range(len(ordre)), ordre)
    ax.set_xlim(0, 1)
    ax.set_xlabel("F1 de la culture (TempCNN)")
    ax.grid(axis="x", color="#ececec")
    ax.set_axisbelow(True)
    fig.legend(handles=[Line2D([], [], marker=m, color=c, ls="", ms=7, label=l) for m, c, l in ex.values()], loc="outside lower center", ncols=4)
    enregistrer(fig, "r06_f1_cultures")


def precocite():
    p = lire("precocite")
    mois = list(dict.fromkeys(p.mois))
    ex = {"B": ("o-", "#2F8F4E", "B, blocs cachés"), "C Tadla": ("D--", "#E2641E", "C, Tadla jamais vu"), "D bis": ("X:", "#B3382C", "D bis, autre campagne")}
    fig, ax = plt.subplots(figsize=(LARGEUR, 3.1))
    for e, (s, c, l) in ex.items():
        g = p[p.examen == e].groupby("mois").f1_macro.agg(["mean", "min", "max"]).loc[mois]
        ax.fill_between(range(len(mois)), g["min"], g["max"], color=c, alpha=0.18, lw=0)
        ax.plot(g["mean"], s, color=c, lw=2, ms=6, label=l)
        ax.text(len(mois) - 0.9, g["mean"].iloc[-1], virgule(g["mean"].iloc[-1]), color=c, va="center")
    ax.set_xticks(range(len(mois)), [f"fin\n{m}" for m in mois], fontsize=8.5)
    ax.set_ylabel("F1 macro (TempCNN)")
    ax.set_ylim(0, 1)
    ax.set_xlim(-0.2, len(mois) - 0.45)
    ax.grid(axis="y", color="#ececec")
    ax.legend(loc="lower right", ncols=1)
    enregistrer(fig, "r07_precocite")


def precocite_cultures():
    p = lire("precocite_previsions")
    p = p[(p.examen == "B")]
    mois = list(dict.fromkeys(p.mois))
    t = []
    for m, g in p.groupby("mois", sort=False):
        for c in ORDRE:
            t.append(dict(culture=c, mois=m, f1=2 * ((g.vrai == c) & (g.prevu == c)).sum() / max(1, (g.vrai == c).sum() + (g.prevu == c).sum())))
    t = pd.DataFrame(t)
    t.round(4).to_csv(cfg.TABLES / "precocite_cultures.csv", index=False)
    fig, axes = plt.subplots(2, 4, figsize=(LARGEUR, 3.4), sharex=True, sharey=True)
    for ax, c in zip(axes.flat, [c for c in ORDRE if c != "Autres"]):
        y = t[t.culture == c].f1.to_numpy()
        ax.fill_between(range(len(mois)), 0, y, color=COULEURS[c], alpha=0.3, lw=0)
        ax.plot(y, color=COULEURS[c], lw=2)
        ax.axhline(0.8, color="#9a9a9a", lw=0.8, ls="--")
        ax.set_title(c, fontsize=9.5)
        ax.set_ylim(0, 1)
        ax.set_xticks(range(len(mois)), [m[0].upper() for m in mois])
    for ax in axes[:, 0]:
        ax.set_ylabel("F1")
    enregistrer(fig, "r08_precocite_cultures")


def sources():
    s = lire("sources")
    fig, ax = plt.subplots(figsize=(LARGEUR, 2.8))
    noms, ex = ["Sentinel-1 seul", "Sentinel-2 seul", "Sentinel-1 et 2"], ["B", "C Tadla", "D bis"]
    couleurs, motifs = ["#8a8a8a", "#6FA287", "#1F6F78"], ["//", "", ""]
    for k, (n, c, h) in enumerate(zip(noms, couleurs, motifs)):
        g = s[s.source == n].groupby("examen").f1_macro.agg(["mean", "min", "max"]).loc[ex]
        x = np.arange(len(ex)) + (k - 1) * 0.27
        ax.bar(x, g["mean"], 0.25, color=c, hatch=h, edgecolor="white", label=n)
        ax.errorbar(x, g["mean"], [g["mean"] - g["min"], g["max"] - g["mean"]], fmt="none", ecolor="#1b1b1b", lw=1)
        for a, v, m in zip(x, g["mean"], g["max"]):
            ax.text(a, m + 0.015, virgule(v), ha="center", fontsize=8.5)
    ax.set_xticks(range(len(ex)), ["B, blocs cachés", "C, Tadla jamais vu", "D bis, autre campagne"])
    ax.set_ylabel("F1 macro (TempCNN)")
    ax.set_ylim(0, 1)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=3)
    enregistrer(fig, "r09_sources")


def confiance():
    c = lire("confiance")
    fig, axes = plt.subplots(1, 2, figsize=(LARGEUR, 2.9))
    ex = {"B": ("o-", "#2F8F4E", "B, blocs cachés"), "C Tadla": ("D--", "#E2641E", "C, Tadla"), "D bis": ("X:", "#B3382C", "D bis, autre campagne")}
    axes[0].plot([0.2, 1], [0.2, 1], color="#9a9a9a", lw=1)
    for e, (s, col, l) in ex.items():
        g = c[c.examen == e].assign(juste=lambda t: t.vrai == t.prevu)
        k = np.minimum((g.confiance * 10).astype(int), 9)
        q = g.groupby(k).agg(x=("confiance", "mean"), y=("juste", "mean"), n=("juste", "size"))
        q = q[q.n >= 20]
        axes[0].plot(q.x, q.y, s, color=col, ms=5, label=l)
        o = g.sort_values("confiance", ascending=False).juste.to_numpy()
        axes[1].plot(100 * np.arange(1, len(o) + 1) / len(o), 100 * np.cumsum(o) / np.arange(1, len(o) + 1), s[1:], color=col, lw=2)
    axes[0].set_xlabel("Confiance annoncée")
    axes[0].set_ylabel("Part de réponses justes")
    axes[0].set_xlim(0.2, 1)
    axes[0].set_ylim(0, 1)
    axes[1].set_xlabel("Parcelles gardées, des plus sûres aux moins sûres (%)", fontsize=9)
    axes[1].set_ylabel("Exactitude (%)")
    axes[1].set_xlim(5, 100)
    axes[1].set_ylim(40, 101)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    enregistrer(fig, "r10_confiance")


def ameliorations():
    f = [lire(f"amelioration_tour{k}").assign(tour=k) for k in (1, 2, 3) if (T / f"amelioration_tour{k}.csv").exists()]
    a = pd.concat(f)
    m = a.groupby(["tour", "variante", "examen"], sort=False).f1_macro.mean().groupby(["tour", "variante"], sort=False).mean().reset_index()
    base = m[m.variante.str.startswith("0.")].f1_macro.mean()
    m = m[~m.variante.str.startswith("0.")]
    fig, ax = plt.subplots(figsize=(LARGEUR, 0.25 * len(m) + 1.2))
    couleurs = {1: "#C7A24A", 2: "#1F6F78", 3: "#8A3A6E"}
    y = np.arange(len(m))[::-1]
    ax.axvline(base, color="#1b1b1b", lw=1.2)
    ax.text(base + 0.002, len(m) - 0.35, f"TempCNN de départ : {virgule(base, 3)}", fontsize=9, va="bottom")
    for yy, l in zip(y, m.itertuples()):
        ax.plot([base, l.f1_macro], [yy, yy], color=couleurs[l.tour], lw=2.2)
        ax.plot(l.f1_macro, yy, "o", color=couleurs[l.tour], ms=6)
        ax.text(l.f1_macro + (0.005 if l.f1_macro >= base else -0.005), yy, virgule(l.f1_macro, 3), va="center", ha="left" if l.f1_macro >= base else "right", fontsize=8.5)
    ax.set_yticks(y, [v.split(". ", 1)[1] for v in m.variante], fontsize=9)
    ax.set_xlim(m.f1_macro.min() - 0.04, max(base, m.f1_macro.max()) + 0.05)
    ax.set_ylim(-0.7, len(m) + 0.4)
    ax.set_xlabel("F1 macro moyen sur les trois transferts d'essai (Haouz, Settat, Souss)")
    fig.legend(handles=[Line2D([], [], marker="o", color=couleurs[k], label=f"tour {k}") for k in sorted(m.tour.unique())], loc="outside lower center", ncols=3)
    enregistrer(fig, "r11_ameliorations")


def causes():
    e = lire("erreurs_regardees")
    n = e.cause.value_counts()
    fig, ax = plt.subplots(figsize=(LARGEUR, 2.5))
    ax.barh(n.index[::-1], n[::-1], color="#1F6F78", height=0.66)
    for i, v in enumerate(n[::-1]):
        ax.text(v + 0.2, i, v, va="center")
    ax.set_xlabel(f"Parcelles, sur les {len(e)} erreurs regardées")
    enregistrer(fig, "r12_causes_erreurs")


def shap():
    s = lire("shap")
    fig, axes = plt.subplots(1, 2, figsize=(LARGEUR, 3.5), width_ratios=[1, 1.7])
    v = 100 * s.groupby("variable").importance.sum().sort_values() / s.culture.nunique()
    pheno = set(s[s.periode == "-"].variable)
    v = v.tail(12)
    axes[0].barh(v.index, v, color=["#8A3A6E" if n in pheno else "#6F8FD0" if n in ("VV", "VH", "VH-VV") else "#2F8F4E" for n in v.index], height=0.7)
    axes[0].set_xlabel("Part de l'importance (%)")
    axes[0].tick_params(axis="y", labelsize=8.5)
    axes[0].set_xlim(0, v.max() * 1.45)
    familles = [("#2F8F4E", "optique", True), ("#6F8FD0", "radar", True), ("#8A3A6E", "phénologie", bool(pheno & set(v.index)))]
    axes[0].legend(handles=[Patch(color=c, label=n) for c, n, ici in familles if ici], loc="lower right", fontsize=8)
    d = s[s.periode != "-"].assign(periode=lambda t: t.periode.astype(int))
    m = d.pivot_table(index="culture", columns="periode", values="importance", aggfunc="sum").reindex(ORDRE) * 100
    im = axes[1].imshow(m, aspect="auto", cmap="YlGnBu")
    axes[1].set_yticks(range(len(m)), m.index, fontsize=8.5)
    x = [(t, n) for t, n in MOIS if t < 29][::2]
    axes[1].set_xticks([t for t, _ in x], [n for _, n in x])
    axes[1].set_title("Quand regarde-t-il ?")
    axes[1].spines[:].set_visible(False)
    axes[1].tick_params(axis="y", length=0)
    fig.colorbar(im, ax=axes[1], label="Importance (%)", pad=0.02)
    enregistrer(fig, "r17_shap")


def effectif():
    e = lire("effectif_apprentissage").groupby("parcelles_apprentissage").f1_macro.agg(["mean", "min", "max"])
    fig, ax = plt.subplots(figsize=(LARGEUR, 2.6))
    ax.fill_between(e.index, e["min"], e["max"], color="#1F6F78", alpha=0.18, lw=0)
    ax.plot(e.index, e["mean"], "o-", color="#1F6F78", lw=2)
    for x, y in e["mean"].items():
        ax.annotate(virgule(y), (x, y), (0, 8), textcoords="offset points", ha="center", fontsize=9)
    ax.set_xscale("log")
    ax.set_xticks(e.index, [f"{x}" for x in e.index])
    ax.minorticks_off()
    ax.set_ylim(e["min"].min() - 0.06, 1)
    ax.set_xlabel("Nombre de parcelles d'apprentissage (échelle logarithmique)")
    ax.set_ylabel("F1 macro, examen B")
    enregistrer(fig, "r19_effectif")


def tailles():
    t = lire("taille_parcelles")
    fig, ax = plt.subplots(figsize=(LARGEUR, 2.6))
    ordre = ["< 0,25", "0,25 à 0,5", "0,5 à 1", "1 à 2", "2 à 5", "> 5"]
    for k, (v, c, m) in enumerate((("intérieur (retrait de 10 m)", "#1F6F78", "o-"), ("parcelle entière", "#C7A24A", "s--"))):
        g = t[t.version == v].set_index("taille").loc[ordre]
        ax.plot(range(6), 100 * g.exactitude, m, color=c, lw=2, label=v)
    ax.set_xticks(range(6), [f"{o}\n({n} parc.)" for o, n in zip(ordre, g.parcelles)])
    ax.set_xlabel("Surface de la parcelle (ha)")
    ax.set_ylabel("Exactitude (%), examen B")
    ax.legend(loc="lower right")
    enregistrer(fig, "r20_tailles")


def annee():
    """Pourquoi l'examen D échoue : la même étiquette ne désigne pas la même saison d'une campagne à l'autre."""
    j = charger("hiver")
    d = (j.p.region == "Doukkala").to_numpy()
    c24, c25 = d & (j.p.campagne == 2024).to_numpy(), d & (j.p.campagne == 2025).to_numpy()
    autre24 = (j.p.campagne == 2024).to_numpy()
    fig, axes = plt.subplots(1, 3, figsize=(LARGEUR, 2.5), sharey=True)
    for ax, c in zip(axes, ["Blé", "Pomme de terre", "Non cultivé"]):
        for k, s, col, l in ((c24 if (c24 & (j.y == c)).sum() >= 30 else autre24, "-", COULEURS[c], "2023-2024"), (c25, "--", "#1b1b1b", "2024-2025")):
            v = j.optique[k & (j.y == c)][:, :, 10]
            q = np.percentile(v, [25, 50, 75], axis=0)
            ax.fill_between(range(30), q[0], q[2], color=col, alpha=0.16, lw=0)
            ax.plot(q[1], s, color=col, lw=1.9, label=l)
        ax.set_title(c)
        m = [(t, n) for t, n in MOIS if t < 29][::3]
        ax.set_xticks([t for t, _ in m], [n for _, n in m])
        ax.set_ylim(0, 1)
        ax.legend(fontsize=8, loc="upper left" if c != "Pomme de terre" else "upper right")
    axes[0].set_ylabel("NDVI, Doukkala")
    enregistrer(fig, "r21_deux_campagnes")


def ete():
    c = lire("comparaison_ete")
    n = lire("notes_par_culture_ete")
    fig, axes = plt.subplots(1, 2, figsize=(LARGEUR, 3.1), width_ratios=[1, 1.1])
    g = c[c.examen == "B"].sort_values("f1_macro")
    for i, l in enumerate(g.itertuples()):
        axes[0].plot([l.f1_bas, l.f1_haut], [i, i], color=MODELES[l.modele], lw=2)
        axes[0].plot(l.f1_macro, i, "o", color=MODELES[l.modele], ms=6)
        axes[0].text(l.f1_haut + 0.015, i, virgule(l.f1_macro), va="center", fontsize=8.5)
    axes[0].set_yticks(range(len(g)), [court(m) for m in g.modele])
    axes[0].set_xlim(max(0, g.f1_bas.min() - 0.05), 1.08)
    axes[0].set_xlabel("F1 macro, examen B")
    axes[0].set_title("Modèles")
    meilleur = g.modele.iloc[-1]
    q = n[(n.examen == "B") & (n.modele == meilleur) & (n.parcelles >= 30)].sort_values("f1")
    axes[1].barh(q.culture, q.f1, color=[COULEURS[x] for x in q.culture], height=0.7)
    for i, v in enumerate(q.f1):
        axes[1].text(v + 0.015, i, virgule(v), va="center", fontsize=8.5)
    axes[1].set_xlim(0, 1.1)
    axes[1].set_title(f"Cultures, avec {meilleur}")
    axes[1].set_xlabel("F1")
    enregistrer(fig, "r22_modele_ete")


def scp():
    """Matrices de confusion de la même forêt aléatoire, dans QGIS et dans Python."""
    q = json.loads((T / "qgis_scp.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(LARGEUR, 2.9), sharey=True)
    for ax, k, t in zip(axes, ("SCP", "Python"), ("Extension SCP dans QGIS", "scikit-learn dans Python")):
        m = np.array(q[k]["confusion"])
        ax.imshow(m / m.sum(1, keepdims=True), cmap="BuGn", vmin=0, vmax=1)
        for i in range(len(m)):
            for j in range(len(m)):
                if m[i, j]:
                    ax.text(j, i, m[i, j], ha="center", va="center", fontsize=9, color="white" if m[i, j] / m[i].sum() > 0.6 else "#1b1b1b")
        ax.set_xticks(range(len(m)), q["classes"], rotation=35, ha="right", fontsize=8.5)
        ax.set_yticks(range(len(m)), q["classes"], fontsize=8.5)
        ax.set_title(f"{t} : {virgule(100 * q[k]['exactitude'], 1)} %", fontsize=9.5)
        ax.tick_params(length=0)
    axes[0].set_ylabel("Culture relevée")
    enregistrer(fig, "r23_scp_python")


def organigramme():
    fig, ax = plt.subplots(figsize=(LARGEUR, 7.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 112)
    ax.axis("off")

    def boite(x, y, l, h, titre, texte="", fond="white", couleur="#1b1b1b"):
        ax.add_patch(Rectangle((x, y), l, h, fc=fond, ec="#1b1b1b", lw=0.9))
        ax.text(x + l / 2, y + h - 2.1 if texte else y + h / 2, titre, ha="center", va="top" if texte else "center", fontsize=9, fontweight="bold", color=couleur)
        if texte:
            ax.text(x + l / 2, y + h - 5.4, texte, ha="center", va="top", fontsize=8, linespacing=1.25, color=couleur)

    def fleche(a, b):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, lw=1, color="#1b1b1b", shrinkA=0, shrinkB=0))

    for y, h, t in ((90, 20, "DONNÉES"), (63.5, 24, "PRÉPARATION"), (33, 28, "MODÈLES ET EXAMENS"), (2, 28.5, "PRODUITS")):
        ax.add_patch(Rectangle((0, y), 5, h, fc="#1F6F78", ec="none"))
        ax.text(2.5, y + h / 2, t, rotation=90, ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
    boite(9, 92, 27, 16, "Vérité terrain", "10 383 parcelles\n6 régions, 2 campagnes\n(figshare 28486022)")
    boite(40, 92, 27, 16, "Sentinel-1 et 2", "Google Earth Engine\n39 périodes de 10 jours\npar campagne")
    boite(71, 92, 27, 16, "AlphaEarth", "64 nombres par an\n2 années civiles")
    boite(9, 65.5, 27, 20, "Nettoyage", "étiquettes, géométries,\nparcelles superposées,\nsol nu qui verdit,\nretrait de 10 m")
    boite(40, 65.5, 58, 20, "Séries par parcelle", "Cloud Score+ ≥ 0,60, médiane de 10 jours, orbites radar moyennées\n7 indices, trous comblés après la coupe de la série, lissage\n9 classes d'hiver, 8 classes d'été")
    boite(9, 49, 27, 11, "Réglage", "25 essais par modèle,\nblocs jamais notés")
    boite(40, 49, 58, 11, "Onze méthodes", "naïf ; logistique, SVM, forêt, XGBoost ;\nTempCNN, GRU, Transformer ; trois sur AlphaEarth")
    boite(9, 35, 89, 11, "Quatre examens", "A parcelles au hasard     B blocs de 5 km     C région jamais vue     D autre campagne\nprécocité, sources, effectif, taille, confiance, SHAP, 60 erreurs regardées, trois tours d'amélioration")
    boite(9, 17, 40, 11, "Carte du Tadla", "SNIC, fusion, 5 réseaux,\nconfiance et zone d'applicabilité")
    boite(58, 17, 40, 11, "Note de chaque usage", "F1, intervalles par bloc,\ntest de McNemar")
    boite(9, 3.5, 89, 9, "Carte, tableaux et figures", fond="#1F6F78", couleur="white")
    for a, b in (((22.5, 92), (22.5, 85.5)), ((53.5, 92), (53.5, 85.5)), ((84.5, 92), (84.5, 85.5)), ((36, 75.5), (40, 75.5)), ((22.5, 65.5), (22.5, 60)), ((69, 65.5), (69, 60)),
                 ((36, 54.5), (40, 54.5)), ((69, 49), (69, 46)), ((29, 35), (29, 28)), ((78, 35), (78, 28)), ((29, 17), (29, 12.5)), ((78, 17), (78, 12.5))):
        fleche(a, b)
    enregistrer(fig, "m12_organigramme")


def decoupage():
    """Le même carré de 2,4 km avant et après la fusion. Aucun contour relevé n'est dessiné."""
    import geopandas as gpd
    import shapely
    from importlib import import_module
    from outils import lire_gpkg
    carte = import_module("15_carte_tadla")
    num, s2, s1 = carte.brutes()
    c = carte.contours(num)
    r = lire_gpkg(cfg.TABLES.parent / "carte_tadla.gpkg")
    p = lire_gpkg(cfg.TRAITE / "parcelles_modele.gpkg")
    p = p[p.region == "Tadla"].geometry.centroid
    # Le carré qui contient le plus de parcelles relevées : là où le découpage peut être jugé
    xy = np.c_[p.x, p.y]
    n = [(np.abs(xy - q).max(1) < 1200).sum() for q in xy]
    x, y = xy[int(np.argmax(n))]
    boite = shapely.box(x - 1200, y - 1200, x + 1200, y + 1200)
    u, v = c[c.intersects(boite)], r[r.intersects(boite)]
    b = cfg.BANDES_S2
    k = u.index.to_numpy()
    s = s2[k, 18]  # fin février : le blé est à son maximum
    ndvi = (s[:, b.index("B8")] - s[:, b.index("B4")]) / (s[:, b.index("B8")] + s[:, b.index("B4")])
    fig, axes = plt.subplots(1, 2, figsize=(LARGEUR, 3.7))
    u.assign(ndvi=ndvi).plot("ndvi", ax=axes[0], cmap="YlGn", vmin=0.1, vmax=0.9, edgecolor="white", lw=0.35, missing_kwds=dict(color="#dddddd"))
    fonds = {**COULEURS, "Bâti": "#d5d5d5", "Eau": "#9cc3d9"}
    v.plot(ax=axes[1], color=[fonds.get(a, "#888888") for a in v.culture], edgecolor="white", lw=0.35)
    for ax, t in zip(axes, (f"Unités SNIC ({len(u)}), NDVI de fin février", f"Parcelles après fusion ({len(v)})")):
        ax.set_xlim(x - 1200, x + 1200)
        ax.set_ylim(y - 1200, y + 1200)
        ax.set(xticks=[], yticks=[], xlabel="", ylabel="")
        ax.spines[:].set_visible(True)
        ax.set_title(t)
    axes[1].plot([x + 600, x + 1100], [y - 1100] * 2, color="black", lw=2.5)
    axes[1].text(x + 850, y - 1060, "500 m", ha="center", va="bottom", fontsize=9, bbox=dict(fc="white", ec="none", pad=1.2))
    la = [a for a in [*ORDRE, "Bâti"] if (v.culture == a).any()]
    fig.legend(handles=[Patch(color=fonds[a], label=a) for a in la], loc="outside lower center", ncols=5, fontsize=8.5)
    enregistrer(fig, "r13_decoupage")


def couverture():
    """Une fenêtre de 15 km sur 9, sans cadre ni texte : l'image de couverture du tutoriel."""
    import shapely
    from outils import lire_gpkg
    r = lire_gpkg(cfg.TABLES.parent / "carte_tadla.gpkg")
    x0, y0, x1, y1 = r.total_bounds
    c = r.geometry.representative_point()
    n, bx, by = np.histogram2d(c.x, c.y, bins=(int((x1 - x0) // 1000), int((y1 - y0) // 1000)), weights=r.ha)
    # La fenêtre la plus remplie de cultures variées
    meilleur = max(((n[i:i + 15, k:k + 9].sum(), i, k) for i in range(n.shape[0] - 15) for k in range(n.shape[1] - 9)))
    x, y = bx[meilleur[1]], by[meilleur[2]]
    v = r[r.intersects(shapely.box(x, y, x + 15000, y + 9000))]
    fig = plt.figure(figsize=(LARGEUR, LARGEUR * 0.6))
    ax = fig.add_axes([0, 0, 1, 1])
    v.plot(ax=ax, color=[{**COULEURS, "Bâti": "#d9d9d9", "Eau": "#9cc3d9"}.get(a, "#999999") for a in v.culture], edgecolor="white", lw=0.15)
    ax.set_xlim(x, x + 15000)
    ax.set_ylim(y, y + 9000)
    ax.set_axis_off()
    fig.savefig(cfg.FIGURES / "couverture_tadla.png", dpi=250)
    plt.close(fig)


def controle_photo():
    """Huit photos du contrôle : ce que la carte annonçait, et ce que la photo montre."""
    d = lire("controle_photo_annonce").merge(lire("controle_photo_lecture"), on="rang").set_index("rang")
    fig, axes = plt.subplots(2, 4, figsize=(LARGEUR, 3.95))
    for ax, n in zip(axes.flat, (142, 138, 20, 36, 130, 154, 118, 155)):
        im = plt.imread(cfg.RACINE / "captures" / "controle_carte" / f"planche_{(n - 1) // 20 + 1:02d}.jpg")
        k = (n - 1) % 20
        x, y = k % 5 * 380, k // 5 * 380
        ax.imshow(im[y + 28:y + 380, x + 14:x + 366])
        l = d.loc[n]
        juste = (l.lecture == "arbres") == (l.culture in ("Olivier", "Agrumes"))
        ax.set_title(f"Carte : {l.culture.lower()} ({100 * l.confiance:.0f} %)", fontsize=8.5, loc="left", pad=3)
        ax.set_xlabel(f"Photo : {l.lecture}", fontsize=8.5, color="#2F6B45" if juste else "#B3382C", loc="left", labelpad=3)
        ax.set(xticks=[], yticks=[])
        ax.spines[:].set_visible(False)
    enregistrer(fig, "r24_controle_photo")


def surfaces_mois():
    t = lire("carte_surfaces_mois").set_index("mois").fillna(0) / 1000
    fig, ax = plt.subplots(figsize=(LARGEUR, 3.4))
    bas = np.zeros(len(t))
    for a in ORDRE:
        if a in t:
            ax.bar(range(len(t)), t[a], bottom=bas, color=COULEURS[a], width=0.78, label=a, edgecolor="white", lw=0.5)
            for i, v in enumerate(t[a]):
                if v > 5.5:
                    ax.text(i, bas[i] + v / 2, virgule(v, 0), ha="center", va="center", fontsize=8.5, color="white" if a not in ("Non cultivé", "Blé") else "black")
            bas += t[a].to_numpy()
    ax.set_xticks(range(len(t)), [f"fin {m}" for m in t.index], rotation=0, fontsize=8.5)
    ax.set_ylabel("Surface annoncée (milliers d'ha)")
    fig.legend(loc="outside lower center", ncols=5, fontsize=8.5)
    enregistrer(fig, "r14_surfaces_mois")


if __name__ == "__main__":
    toutes = dict(organigramme=organigramme, modeles=modeles, transfert=transfert, confusions=confusions, cultures=cultures, precocite=precocite, precocite_cultures=precocite_cultures,
                  sources=sources, confiance=confiance, ameliorations=ameliorations, causes=causes, shap=shap, effectif=effectif, tailles=tailles, annee=annee, ete=ete, scp=scp, decoupage=decoupage, surfaces_mois=surfaces_mois, controle_photo=controle_photo, couverture=couverture)
    for nom in sys.argv[1:] or toutes:
        try:
            toutes[nom]()
            print(nom, flush=True)
        except FileNotFoundError as e:
            print(nom, ": tableau absent,", e.filename or e)
