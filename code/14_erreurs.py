"""Étape 14 - Regarder une par une des parcelles mal classées.

On tire 60 erreurs du TempCNN à l'examen B, réparties entre les confusions les plus fréquentes.
Pour chacune : sa courbe NDVI, la courbe habituelle de sa vraie culture et celle de la culture annoncée.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as cfg
from jeu import charger
from style import COULEURS, MOIS, enregistrer, virgule

NB, PAR_PAGE = 60, 12
j = charger("hiver")
v = pd.read_csv(cfg.TABLES / "previsions_tempcnn_hiver.csv")
v = v[v.examen == "B"].groupby("num").agg(vrai=("vrai", "first"), prevu=("prevu", lambda s: s.mode()[0]), accord=("prevu", lambda s: s.value_counts().iloc[0]))
faux = v[v.vrai != v.prevu].copy()
print(f"{len(faux)} parcelles fausses sur {len(v)} ({100 * len(faux) / len(v):.1f} %)")

# Tirage : au moins une par confusion fréquente, puis au prorata
paires = faux.groupby(["vrai", "prevu"]).size().sort_values(ascending=False)
part = np.maximum(1, np.floor(NB * paires / paires.sum())).astype(int)
part = part[part.cumsum() <= NB]
tirage = pd.concat([faux[(faux.vrai == a) & (faux.prevu == b)].sample(n, random_state=cfg.GRAINE) for (a, b), n in part.items()])
reste = faux.drop(tirage.index).sample(NB - len(tirage), random_state=cfg.GRAINE)
tirage = pd.concat([tirage, reste]).sort_values(["vrai", "prevu"]).reset_index()

infos = j.p.set_index("num")
ligne = pd.Series(np.arange(len(j.y)), index=j.p.num.to_numpy())
ndvi = j.optique[:, :, 10]
lieu = (j.p.region + " " + j.p.campagne.astype(str)).to_numpy(str)


def habituelle(culture, endroit):
    """Courbe médiane de la culture au même endroit la même année ; sinon, dans toutes les régions."""
    k = (j.y == culture) & (lieu == endroit)
    return np.median(ndvi[k], 0) if k.sum() >= 10 else np.median(ndvi[j.y == culture], 0)


for page in range(0, NB, PAR_PAGE):
    fig, axes = plt.subplots(4, 3, figsize=(9.6, 10.5), sharex=True, sharey=True)
    for ax, (n, r) in zip(axes.flat, tirage.iloc[page:page + PAR_PAGE].iterrows()):
        i = ligne[r.num]
        x = np.arange(ndvi.shape[1])
        ax.plot(x, habituelle(r.vrai, lieu[i]), color=COULEURS[r.vrai], lw=1.6, label=f"{r.vrai} (relevé)")
        ax.plot(x, habituelle(r.prevu, lieu[i]), color=COULEURS[r.prevu], lw=1.6, ls="--", label=f"{r.prevu} (annoncé)")
        ax.plot(x, ndvi[i], color="black", lw=1.8)
        p = infos.loc[r.num]
        ax.axvline(p.periode_releve, color="#B0B0B0", lw=0.8, ls=":")
        ax.set_title(f"{n + 1}. n° {r.num} · {lieu[i]} · {virgule(p.ha, 1)} ha\n{p.culture} → {r.prevu}", fontsize=8.5)
        ax.legend(fontsize=7, loc="upper left", handlelength=1.6)
        ax.set(ylim=(0, 1), xlim=(0, len(x) - 1))
        ax.set_xticks([m for m, _ in MOIS if m < len(x)][::2], [t for m, t in MOIS if m < len(x)][::2])
    fig.supylabel("NDVI", fontsize=10)
    enregistrer(fig, f"erreurs_{page // PAR_PAGE + 1}")
tirage["culture"] = infos.loc[tirage.num, "culture"].to_numpy()
tirage["lieu"] = lieu[ligne[tirage.num]]
for c in ("ha", "ndvi_max", "pixels_purs", "date"):
    tirage[c] = infos.loc[tirage.num, c].to_numpy()
tirage.insert(0, "rang", np.arange(1, NB + 1))
tirage.to_csv(cfg.TABLES / "erreurs_a_regarder.csv", index=False)
