"""Étape 13 - Apprendre le modèle final sur toutes les parcelles, puis l'enregistrer.

Les notes du rapport viennent des examens (étapes 8 à 12). Ici on ne note plus rien : on garde
tout pour apprendre, parce que la carte doit profiter de toutes les parcelles connues.

Deux versions : « final » (optique et radar) dessine la carte ; « optique » (Sentinel-2 seul) sert
quand le radar manque.

Sorties dans « modeles », pour chaque version :
- tempcnn_<version>.pt     cinq réseaux appris avec cinq graines (PyTorch) ;
- tempcnn_<version>.onnx   les mêmes réunis en un seul fichier, lisible sans PyTorch ;
- domaine_<version>.npz    de quoi savoir si une parcelle ressemble à celles qu'on connaît ;
- fiche_<version>.json     classes, dates, bandes, seuil : tout ce qu'il faut pour s'en servir.
"""
import json

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors
from torch import nn

import config as cfg
from jeu import INDICES, SAISONS, charger
from modeles_dl import RESEAUX, Reseau

GRAINES = (0, 1, 2, 3, 4)
G_CNN = json.loads((cfg.TABLES / "reglages_tempcnn_hiver.json").read_text(encoding="utf-8"))["TempCNN"]["reglages"]


class Ensemble(nn.Module):
    """Cinq réseaux et leur normalisation dans un seul bloc : il reçoit les mesures brutes, il rend des probabilités."""

    def __init__(self, reseaux):
        super().__init__()
        self.reseaux = nn.ModuleList([r.r for r in reseaux])
        self.register_buffer("moyenne", torch.from_numpy(reseaux[0].moyenne.astype("float32")))
        self.register_buffer("ecart", torch.from_numpy(reseaux[0].ecart.astype("float32")))

    def forward(self, x):
        x = (x - self.moyenne) / self.ecart
        return torch.stack([torch.softmax(r(x), 1) for r in self.reseaux]).mean(0)


def apprendre(j, x, chemin, graines=GRAINES):
    """Si le fichier .pt existe déjà, on le relit. Pour tout réapprendre, efface-le."""
    if chemin.exists():
        reseaux = []
        for g in graines:
            r = Reseau("TempCNN", G_CNN, g)
            r.moyenne, r.ecart = x.mean((0, 1)), x.std((0, 1)) + 1e-6
            r.r = RESEAUX["TempCNN"](x.shape[2], x.shape[1], len(set(j.y)), **{k: v for k, v in G_CNN.items() if k in ("largeur", "abandon", "noyau")})
            reseaux.append(r)
        m = Ensemble(reseaux)
        m.load_state_dict(torch.load(chemin))
        return m.eval()
    m = Ensemble([Reseau("TempCNN", G_CNN, g).fit(x, j.y) for g in graines]).eval()
    torch.save(m.state_dict(), chemin)
    return m


class Domaine:
    """Zone d'applicabilité (Meyer et Pebesma, 2021) : distance à la parcelle connue la plus proche,
    divisée par la distance moyenne entre parcelles connues. Seuil : 95 % des parcelles connues,
    chacune comparée aux parcelles des AUTRES blocs de 5 km."""

    def __init__(self, x=None, blocs=None, axes=20):
        if x is None:
            return
        a = x.reshape(len(x), -1)
        self.m, self.s = a.mean(0), a.std(0) + 1e-6
        pca = PCA(axes, random_state=cfg.GRAINE).fit((a - self.m) / self.s)
        self.axes, self.part = pca.components_, float(pca.explained_variance_ratio_.sum())
        self.ref = self.projeter(x)
        rng = np.random.default_rng(cfg.GRAINE)
        u, v = rng.integers(0, len(a), (2, 200_000))
        self.moyenne = float(np.linalg.norm(self.ref[u] - self.ref[v], axis=1).mean())
        d = np.zeros(len(a))
        for app, test in GroupKFold(10).split(a, groups=blocs):
            d[test] = NearestNeighbors(n_neighbors=1).fit(self.ref[app]).kneighbors(self.ref[test])[0][:, 0]
        self.seuil = float(np.quantile(d / self.moyenne, 0.95))

    def projeter(self, x):
        return ((x.reshape(len(x), -1) - self.m) / self.s) @ self.axes.T

    def indice(self, x):
        return NearestNeighbors(n_neighbors=1).fit(self.ref).kneighbors(self.projeter(x))[0][:, 0] / self.moyenne

    def ecrire(self, chemin):
        np.savez_compressed(chemin, m=self.m.astype("float32"), s=self.s.astype("float32"), axes=self.axes.astype("float32"),
                            ref=self.ref.astype("float32"), moyenne=self.moyenne, seuil=self.seuil, part=self.part)

    @classmethod
    def lire(cls, chemin):
        z, d = np.load(chemin), cls()
        for k in ("m", "s", "axes", "ref"):
            setattr(d, k, z[k])
        d.moyenne, d.seuil, d.part = float(z["moyenne"]), float(z["seuil"]), float(z["part"])
        return d


def exporter_onnx(modele, x, chemin):
    torch.onnx.export(modele, torch.from_numpy(x[:2]), str(chemin), input_names=["serie"], output_names=["probabilites"],
                      dynamic_axes={"serie": {0: "parcelles"}, "probabilites": {0: "parcelles"}}, opset_version=17, dynamo=False)


def verifier_onnx(modele, x, chemin):
    import onnxruntime
    s = onnxruntime.InferenceSession(str(chemin))
    p1 = s.run(None, {"serie": x})[0]
    with torch.no_grad():
        p2 = modele(torch.from_numpy(x)).numpy()
    return float(np.abs(p1 - p2).max())


if __name__ == "__main__":
    torch.set_num_threads(2)
    j = charger("hiver")
    classes = sorted(set(j.y))  # l'ordre des sorties du réseau
    for version, sources in {"final": ("optique", "radar"), "optique": ("optique",)}.items():
        x = j.cube(sources)
        m = apprendre(j, x, cfg.MODELES / f"tempcnn_{version}.pt")
        exporter_onnx(m, x, cfg.MODELES / f"tempcnn_{version}.onnx")
        ecart = verifier_onnx(m, x[:500], cfg.MODELES / f"tempcnn_{version}.onnx")
        d = Domaine(x, j.p.bloc.to_numpy())
        d.ecrire(cfg.MODELES / f"domaine_{version}.npz")
        fiche = dict(modele="TempCNN, moyenne de 5 réseaux", sources=sources, reglages=G_CNN, graines=GRAINES, parcelles=len(j.y), classes=classes,
                     periodes=x.shape[1], debut="1er septembre", pas_jours=10, canaux=cfg.BANDES_S2 + INDICES + ["VV", "VH", "VH-VV"] * ("radar" in sources),
                     seuil_domaine=d.seuil, variance_gardee=d.part, ecart_onnx=ecart)
        (cfg.MODELES / f"fiche_{version}.json").write_text(json.dumps(fiche, indent=2, ensure_ascii=False), encoding="utf-8")
        print(version, json.dumps(fiche, ensure_ascii=False), flush=True)
