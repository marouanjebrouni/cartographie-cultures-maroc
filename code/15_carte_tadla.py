"""Étape 15 - La carte des cultures du périmètre irrigué du Tadla, campagne 2023-2024.

    python code/15_carte_tadla.py serie      réunit les fichiers d'Earth Engine en un seul fichier compressé
    python code/15_carte_tadla.py examen     note la carte sur des parcelles que le modèle n'a pas vues
    python code/15_carte_tadla.py note       refait la note sans réentraîner
    python code/15_carte_tadla.py carte      fusionne les unités, annonce la culture, la confiance et les surfaces
    python code/15_carte_tadla.py mois       ce que la carte disait à la fin de chaque mois
"""
import json
import sys
import time

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

import config as cfg
from jeu import SAISONS, charger, combler, indices, radar
from outils import ecrire_gpkg, lire_gpkg

BRUT = cfg.SATELLITE / "tadla"
SERIE = cfg.TRAITE / "tadla_series.npz"
NB = 31
SEUILS = (0, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.13)  # écart de NDVI toléré entre deux unités voisines
FINS_DE_MOIS = {"novembre": 9, "décembre": 12, "janvier": 15, "février": 18, "mars": 21, "avril": 24, "mai": 27, "juin": 30}
TAILLE_MAX = 20  # ha : 99 % des parcelles relevées au Tadla sont plus petites. Sans cette limite, des friches voisines forment une « parcelle » de 5 000 ha
ARBRES = (0, 5, 10, 20, 30, 40, 50)  # part d'arbres (%) sous laquelle on refuse la réponse « olivier »
SECTEUR = lambda y: np.where(y, "Beni Amir", "Beni Moussa")


# ---------- 1. Lire les fichiers d'Earth Engine ----------
def lire(nom):
    """Un export est coupé en douze bandes d'ouest en est : on les remet bout à bout."""
    fichiers = sorted(BRUT.glob(f"{nom}_b[0-9][0-9].csv")) or [BRUT / f"{nom}.csv"]
    t = pd.concat([pd.read_csv(f, dtype={"num": str}) for f in fichiers]).set_index("num").sort_index().astype("float32")
    assert t.index.is_unique
    return t


def reunir():
    s2 = pd.concat([lire(f"tadla_s2_p{k}") for k in ("00", "11", "21")], axis=1)
    s1 = lire("tadla_s1_p00")
    assert (s2.index == s1.index).all()
    cube = lambda t, b: np.stack([t[[f"{x}_{k:02d}" for x in b]].to_numpy() for k in range(NB)], 1)
    entier = lambda x: np.nan_to_num(x, nan=-1).round().astype("int32" if np.nanmax(x) > 32000 else "int16")  # -1 : pas de mesure
    np.savez_compressed(SERIE, num=s2.index.to_numpy(str), s2=entier(cube(s2, cfg.BANDES_S2)), s1=entier(cube(s1, ["VVa", "VHa", "VVd", "VHd"])))
    print(len(s2), "unités ;", f"{100 * np.isnan(cube(s2, ['B8'])).mean():.1f} % de dates sans image optique claire")


def brutes():
    """Mesures en vraies valeurs, avec NaN là où il n'y a pas d'image."""
    z = np.load(SERIE)
    trou = lambda x, k: np.where(x < 0, np.nan, x).astype("float32") / k
    return z["num"], trou(z["s2"], 1e4), trou(z["s1"], 1e5)


def cube(s2, s1, fin=None):
    """Les mêmes variables que pour les parcelles relevées, calculées de la même façon."""
    s = SAISONS["hiver"]
    fin = fin or s["fin"]
    optique = combler(s2, s["debut"], fin)
    onde = combler(radar(s1), s["debut"], fin)
    return np.nan_to_num(np.concatenate([optique, indices(optique), onde], -1)).astype("float32")


def contours(num):
    c = gpd.read_file(BRUT / "tadla_contours.shp")
    c["num"] = c["num"].astype(str)
    c = c.set_index("num").loc[num].reset_index().to_crs(cfg.UTM)
    c["geometry"] = shapely.make_valid(c.geometry.values)
    occ = lire("tadla_occupation").reindex(num)
    for k in ("bati", "arbres", "eau", "nu"):
        c[k] = occ[k].fillna(0).to_numpy()
    c["ha"] = c.area / 1e4
    return c[["num", "ha", "bati", "arbres", "eau", "nu", "geometry"]]


# ---------- 2. Le modèle ----------
def predire(x, chemin=None):
    """Le fichier ONNX se lit sans PyTorch : la carte se refait sur un PC ordinaire."""
    import onnxruntime
    s = onnxruntime.InferenceSession(str(chemin or cfg.MODELES / "tempcnn_final.onnx"))
    return np.concatenate([s.run(None, {"serie": x[i:i + 4096]})[0] for i in range(0, len(x), 4096)])


def un_reseau(G, graine, x, y, a_juger):
    """Entraîne un TempCNN et rend ses probabilités. Un processus par réseau : c'est plus rapide que plusieurs processeurs pour un seul."""
    import torch
    from modeles_dl import Reseau
    torch.set_num_threads(1)
    return Reseau("TempCNN", G, graine).fit(x, y).predict_proba(a_juger)


def reglages():
    return json.loads((cfg.TABLES / "reglages_tempcnn_hiver.json").read_text(encoding="utf-8"))["TempCNN"]["reglages"]


def regle_arbres(proba, classes, arbres, seuil):
    """Réponse « olivier », mais presque aucun arbre sur la carte mondiale WorldCover : on passe à la culture suivante qui n'est pas un verger.
    Le modèle confond les friches enherbées avec des oliviers clairsemés, parce que leurs courbes de NDVI se ressemblent."""
    p, classes = proba.copy(), list(classes)
    doute = (p.argmax(1) == classes.index("Olivier")) & (np.asarray(arbres) < seuil)
    p[np.ix_(doute, [classes.index("Olivier"), classes.index("Agrumes")])] = 0
    return p / p.sum(1, keepdims=True)


# ---------- 3. Fusionner les unités voisines qui se ressemblent ----------
def voisins(c):
    """Paires d'unités qui partagent un bord d'au moins 20 m."""
    arbre = shapely.STRtree(c.geometry.values)
    a, b = arbre.query(c.geometry.values, predicate="intersects")
    a, b = a[a < b], b[a < b]
    commun = shapely.length(shapely.intersection(shapely.boundary(c.geometry.values[a]), c.geometry.values[b]))
    k = commun >= 20
    return a[k], b[k]


def fusionner(a, b, ndvi, ha, classe, bloque, seuil):
    """On commence par la paire la plus ressemblante. Deux groupes se réunissent si leurs courbes de NDVI
    diffèrent de moins de « seuil » en moyenne, si le modèle y voit la même culture, et si le total reste sous TAILLE_MAX."""
    pere = np.arange(len(ha))
    if seuil == 0:
        return pere
    ndvi, poids = ndvi.copy(), ha.copy()

    def chef(i):
        while pere[i] != i:
            pere[i] = pere[pere[i]]
            i = pere[i]
        return i

    ecart = np.sqrt(((ndvi[a] - ndvi[b]) ** 2).mean(1))
    k = np.flatnonzero((ecart < seuil) & (classe[a] == classe[b]) & ~bloque[a] & ~bloque[b])
    for i in k[np.argsort(ecart[k])]:
        u, v = chef(a[i]), chef(b[i])
        if u != v and poids[u] + poids[v] <= TAILLE_MAX and np.sqrt(((ndvi[u] - ndvi[v]) ** 2).mean()) < seuil:
            ndvi[u] = (ndvi[u] * poids[u] + ndvi[v] * poids[v]) / (poids[u] + poids[v])
            poids[u] += poids[v]
            pere[v] = u
    return np.array([chef(i) for i in range(len(pere))])


def comparer_contours(geom, vraies):
    """Pour chaque parcelle relevée : le groupe qui la recouvre le mieux, et l'IoU (surface commune / surface totale)."""
    arbre = shapely.STRtree(geom)
    p, g = arbre.query(vraies, predicate="intersects")
    commun = shapely.area(shapely.intersection(vraies[p], geom[g]))
    iou = commun / (shapely.area(vraies[p]) + shapely.area(geom[g]) - commun)
    return pd.Series(iou).groupby(p).max().reindex(range(len(vraies)), fill_value=0).to_numpy()


def grouper(valeurs, groupe, poids):
    """Moyenne par groupe, pondérée par la surface, sans compter les mesures absentes."""
    noms, rang = np.unique(groupe, return_inverse=True)
    v = valeurs.reshape(len(valeurs), -1)
    ok = ~np.isnan(v)
    haut, bas = np.zeros((len(noms), v.shape[1])), np.zeros((len(noms), v.shape[1]))
    np.add.at(haut, rang, np.where(ok, v, 0) * poids[:, None])
    np.add.at(bas, rang, ok * poids[:, None])
    with np.errstate(invalid="ignore", divide="ignore"):
        return (haut / bas).reshape((len(noms),) + valeurs.shape[1:]).astype("float32")


def dissoudre(c, groupe):
    noms, rang = np.unique(groupe, return_inverse=True)
    ordre = np.argsort(rang, kind="stable")
    debuts = np.flatnonzero(np.r_[True, np.diff(rang[ordre]) > 0])
    g = c.geometry.values[ordre]
    return np.array([shapely.union_all(m) if len(m) > 1 else m[0] for m in np.split(g, debuts[1:])], object)


# ---------- 4. Les commandes ----------
def preparer():
    num, s2, s1 = brutes()
    c = contours(num)
    x = cube(s2, s1)
    p = lire_gpkg(cfg.TRAITE / "parcelles_modele.gpkg")
    p = p[(p.region == "Tadla")].reset_index(drop=True)
    pi, _, commun = croiser(p.geometry.values, c.geometry.values)
    p["couverte"] = np.bincount(pi, commun, len(p)) / p.area.to_numpy()
    return num, s2, s1, c, x, p


def croiser(a, b):
    i, k = shapely.STRtree(b).query(a, predicate="intersects")
    return i, k, shapely.area(shapely.intersection(a[i], b[k]))


def moities(blocs):
    """La moitié des blocs sert à choisir les seuils, l'autre moitié à les contrôler."""
    noms = np.sort(np.unique(blocs))
    return np.isin(blocs, np.random.default_rng(cfg.GRAINE).permutation(noms)[: len(noms) // 2])


def examen():
    """La carte part des unités SNIC, pas des contours relevés : il faut donc la noter elle aussi.
    Chaque parcelle du Tadla est jugée par un modèle qui n'a rien appris dans son bloc de 5 km.
    L'équipe a aussi visité des parcelles hors de notre limite du périmètre : elles ne sont pas sur la carte, donc pas notées."""
    j, (num, s2, s1, c, x, _) = charger("hiver"), preparer()
    xj, tadla = j.cube(), (j.p.region == "Tadla").to_numpy()
    q, y = j.p[tadla].reset_index(drop=True), j.y[tadla]
    pi, ui, commun = croiser(q.geometry.values, c.geometry.values)
    couverte = np.bincount(pi, commun, len(q)) / q.area.to_numpy()
    arbres = np.bincount(pi, commun * c.arbres.to_numpy()[ui], len(q)) / np.maximum(np.bincount(pi, commun, len(q)), 1e-9)
    courbe = np.zeros((len(q), x.shape[1]))
    np.add.at(courbe, pi, x[ui][:, :, 10] * commun[:, None])
    verdure = (courbe / np.maximum(np.bincount(pi, commun, len(q)), 1e-9)[:, None]).max(1)  # NDVI le plus haut de la campagne
    classes = np.array(sorted(j.classes))
    sortie = dict(num=q.num.to_numpy(str), bloc=q.bloc.to_numpy(str), ha=q.ha.to_numpy(), vrai=y.astype(str), couverte=couverte, arbres=arbres, verdure=verdure, classes=classes.astype(str))
    from joblib import Parallel, delayed
    travaux = []
    for nom, tours in {"B": list(GroupKFold(5).split(q, groups=q.bloc)), "C": [(None, np.arange(len(q)))]}.items():
        sortie[f"proba_{nom}"] = np.zeros((len(q), len(classes)), "float32")
        for _, t in tours:
            garde = ~j.p.bloc.isin(q.bloc[t]).to_numpy() if nom == "B" else ~tadla
            k = np.isin(pi, t)
            travaux.append((nom, garde, k, np.unique(ui[k])))
    G = reglages()
    probas = Parallel(-1, verbose=5)(delayed(un_reseau)(G, g, xj[garde], j.y[garde], x[u]) for _, garde, _, u in travaux for g in (0, 1, 2))
    for i, (nom, _, k, u) in enumerate(travaux):
        pu = np.mean(probas[3 * i: 3 * i + 3], 0)
        np.add.at(sortie[f"proba_{nom}"], pi[k], (pu[np.searchsorted(u, ui[k])] * commun[k][:, None]).astype("float32"))
    for nom in "BC":
        sortie[f"proba_{nom}"] /= np.maximum(sortie[f"proba_{nom}"].sum(1, keepdims=True), 1e-9)
    np.savez_compressed(cfg.TRAITE / "tadla_examen.npz", **sortie)
    noter_carte()


def noter_carte():
    """Choisit le seuil de la règle des arbres sur la moitié des blocs, puis note la carte avec et sans la règle."""
    z = np.load(cfg.TRAITE / "tadla_examen.npz")
    k = z["couverte"] >= 0.5
    y, classes, arbres, ha = z["vrai"][k], z["classes"], z["arbres"][k], z["ha"][k]
    lab = [a for a in classes if (y == a).sum() >= 30]
    choix = moities(z["bloc"][k])
    reponse = lambda nom, s: classes[regle_arbres(z[f"proba_{nom}"][k], classes, arbres, s).argmax(1)]
    note = lambda v, p: f1_score(v, p, labels=lab, average="macro", zero_division=0)
    essais = pd.DataFrame([dict(seuil=s, f1_choix=note(y[choix], reponse("B", s)[choix]), f1_controle=note(y[~choix], reponse("B", s)[~choix]),
                                exactitude_controle=(y == reponse("B", s))[~choix].mean()) for s in ARBRES])
    essais.round(4).to_csv(cfg.TABLES / "carte_regle_arbres.csv", index=False)
    seuil = cfg.SEUIL_ARBRES
    print(f"meilleur seuil de ce calcul : {int(essais.seuil[essais.f1_choix.idxmax()])} % ; seuil gardé : {seuil} %")
    print(essais.round(3).to_string(), "\nseuil d'arbres gardé :", seuil, "%")
    lignes = []
    for nom, texte in (("B", "bloc jamais vu"), ("C", "Tadla jamais vu")):
        for s in (0, seuil):
            p = reponse(nom, s)
            olivier = p == "Olivier"
            lignes.append(dict(modele=texte, regle=s, parcelles=len(y), exactitude=(p == y).mean(), exactitude_surface=np.average(p == y, weights=ha), f1_macro=note(y, p),
                               oliviers_annonces=int(olivier.sum()), oliviers_justes=int((olivier & (y == "Olivier")).sum()), oliviers_releves=int((y == "Olivier").sum())))
        pd.DataFrame(dict(num=z["num"][k], bloc=z["bloc"][k], ha=ha, vrai=y, prevu=p)).to_csv(cfg.TABLES / f"carte_examen_{nom}.csv", index=False)
    t = pd.DataFrame(lignes)
    t.to_csv(cfg.TABLES / "carte_examen.csv", index=False)
    # Une deuxième règle a été essayée : une parcelle qui n'a jamais verdi serait « Non cultivé ». Elle n'est pas gardée (voir le rapport)
    essais = []
    for nom, texte in (("B", "bloc jamais vu"), ("C", "Tadla jamais vu")):
        for v in (0, 0.2, 0.25, 0.3, 0.35):
            avant = reponse(nom, seuil)
            p = np.where(z["verdure"][k] < v, "Non cultivé", avant)
            essais.append(dict(modele=texte, seuil=v, f1_choix=note(y[choix], p[choix]), f1_controle=note(y[~choix], p[~choix]), changees=int((p != avant).sum()),
                               perdues=int(((p != avant) & (avant == y)).sum()), gagnees=int(((p != avant) & (p == y)).sum())))
    pd.DataFrame(essais).round(4).to_csv(cfg.TABLES / "carte_regle_verdure.csv", index=False)
    print(pd.DataFrame(essais).round(3).to_string())
    print(len(z["couverte"]), "parcelles relevées au Tadla,", int(k.sum()), "dans la limite de la carte")
    print(t.round(3).to_string(), flush=True)


def carte():
    t0 = time.time()
    num, s2, s1, c, x, p = preparer()
    fiche = json.loads((cfg.MODELES / "fiche_final.json").read_text(encoding="utf-8"))
    classes, arbres = np.array(fiche["classes"]), cfg.SEUIL_ARBRES
    p = p[p.couverte >= 0.5].reset_index(drop=True)
    pr = regle_arbres(predire(x), classes, c.arbres, arbres)
    classe, ndvi = pr.argmax(1), x[:, :, 10]
    bloque = ((c.bati >= 50) | (c.eau >= 50)).to_numpy()
    print(f"{len(c)} unités, {bloque.sum()} bâties ou en eau, {time.time() - t0:.0f} s", flush=True)

    # Le seuil de fusion est choisi sur la moitié des blocs, puis contrôlé sur l'autre moitié
    a, b = voisins(c)
    choix = moities(p.bloc.to_numpy(str))
    lignes, garde = [], {}
    for s in SEUILS:
        g = fusionner(a, b, ndvi, c.ha.to_numpy(), classe, bloque, s)
        geom = dissoudre(c, g)
        iou = comparer_contours(geom, p.geometry.values)
        lignes.append(dict(seuil=s, groupes=len(geom), ha_moyen=c.ha.sum() / len(geom), iou_choix=iou[choix].mean(), iou_controle=iou[~choix].mean(),
                           iou_sup_50_controle=(iou[~choix] > 0.5).mean()))
        garde[s] = (g, geom, iou)
        print({k: round(float(v), 3) for k, v in lignes[-1].items()}, flush=True)
    t = pd.DataFrame(lignes)
    t.to_csv(cfg.TABLES / "decoupage_fusion.csv", index=False)
    s = t.seuil[t.iou_choix.idxmax()]
    g, geom, _ = garde[s]
    print("seuil gardé :", s)

    # On refait la moyenne des images dans chaque parcelle fusionnée, puis la prévision
    ha = c.ha.to_numpy()
    f2, f1 = grouper(s2, g, ha), grouper(s1, g, ha)
    xf = cube(f2, f1)
    couvert = {k: grouper(c[k].to_numpy("float32")[:, None], g, ha)[:, 0] for k in ("bati", "eau", "arbres")}
    avant = predire(xf)
    pf = regle_arbres(avant, classes, couvert["arbres"], arbres)
    ordre = np.argsort(-pf, 1)
    r = gpd.GeoDataFrame(dict(id=np.arange(1, len(geom) + 1), culture=classes[ordre[:, 0]], confiance=pf.max(1),
                              deuxieme=classes[ordre[:, 1]], confiance2=np.take_along_axis(pf, ordre[:, 1:2], 1)[:, 0]), geometry=geom, crs=cfg.UTM)
    r["ha"] = r.area / 1e4
    r["indice"] = domaine_indice(xf)
    r["hors_domaine"] = r.indice > fiche["seuil_domaine"]
    for k in couvert:
        r[k] = couvert[k]
    r["sans_regle"] = classes[avant.argmax(1)]
    r.loc[r.bati >= 50, "culture"] = "Bâti"
    r.loc[r.eau >= 50, "culture"] = "Eau"
    centre = r.geometry.representative_point().to_crs(4326)
    r["secteur"] = secteur(centre)
    r["ndvi_max"] = xf[:, :, 10].max(1)
    ecrire_gpkg(r, cfg.TABLES.parent / "carte_tadla.gpkg", "carte")
    np.savez_compressed(cfg.TRAITE / "tadla_parcelles.npz", s2=np.nan_to_num(f2 * 1e4, nan=-1).round().astype("int16"),
                        s1=np.nan_to_num(f1 * 1e5, nan=-1).round().astype("int32"), proba=(pf * 255).round().astype("uint8"),
                        ndvi=(xf[:, :, 10] * 100).round().astype("int8"), arbres=couvert["arbres"])
    surfaces(r)
    print(f"carte terminée en {time.time() - t0:.0f} s", flush=True)


def secteur(points):
    """Beni Amir est au nord de l'Oum Er-Rbia, Beni Moussa au sud. Le contour vient de « segmentation_tadla.js »."""
    import re
    js = (cfg.RACINE / "code" / "earth_engine" / "segmentation_tadla.js").read_text(encoding="utf-8")
    bloc = js[js.index("beniAmir"): js.index("beniMoussa")]
    xy = [(float(u), float(v)) for u, v in re.findall(r"\[(-?[\d.]+), ([\d.]+)\]", bloc)]
    return SECTEUR(shapely.contains(shapely.Polygon(xy), points.values))


def domaine_indice(x):
    from sklearn.neighbors import NearestNeighbors
    z = np.load(cfg.MODELES / "domaine_final.npz")
    q = ((x.reshape(len(x), -1) - z["m"]) / z["s"]) @ z["axes"].T
    return NearestNeighbors(n_neighbors=1).fit(z["ref"]).kneighbors(q)[0][:, 0] / float(z["moyenne"])


def surfaces(r):
    """Deux lectures de la surface : toutes les parcelles, puis seulement les parcelles sûres."""
    t = r.pivot_table(index="culture", columns="secteur", values="ha", aggfunc="sum").fillna(0)
    t["Total"] = t.sum(axis=1)
    sur = r[(r.confiance >= 0.7) & ~r.hors_domaine]
    t["Parcelles sûres"] = sur.groupby("culture").ha.sum()
    t["Jamais vertes"] = r[r.ndvi_max < cfg.PLAT].groupby("culture").ha.sum()
    t["Parcelles"] = r.groupby("culture").size()
    o = r[r.sans_regle == "Olivier"]  # et si le seuil d'arbres était un autre ?
    pd.DataFrame([dict(seuil=s, olivier_ha=round(o.ha[o.arbres >= s].sum(), 1)) for s in (0, 10, 20, 30, 40, 50)]).to_csv(cfg.TABLES / "carte_seuil_arbres.csv", index=False)
    t.round(1).to_csv(cfg.TABLES / "carte_surfaces.csv")
    print(t.round(0))


def mois():
    """Un modèle par fin de mois, appris avec les seules images déjà disponibles à cette date."""
    from joblib import Parallel, delayed
    z = np.load(cfg.TRAITE / "tadla_parcelles.npz")
    s2, s1 = np.where(z["s2"] == -1, np.nan, z["s2"]).astype("float32") / 1e4, np.where(z["s1"] == -1, np.nan, z["s1"]).astype("float32") / 1e5
    r = lire_gpkg(cfg.TABLES.parent / "carte_tadla.gpkg")
    sortie, sur, lignes, G = [], [], [], reglages()
    jeux = {nom: (charger("hiver", fin=fin), cube(s2, s1, fin)) for nom, fin in FINS_DE_MOIS.items() if fin < 30}
    probas = Parallel(-1, verbose=5)(delayed(un_reseau)(G, g, j.cube(), j.y, x) for j, x in jeux.values() for g in (0, 1, 2))
    classes = sorted(charger("hiver").classes)
    for i, nom in enumerate(FINS_DE_MOIS):
        p = regle_arbres(np.mean(probas[3 * i: 3 * i + 3], 0), classes, z["arbres"], cfg.SEUIL_ARBRES) if nom in jeux else z["proba"] / 255
        prevu = p.argmax(1)
        if nom not in jeux:  # fin juin, c'est la carte finale : mêmes réponses, à l'arrondi près
            prevu = np.array([classes.index(c) if c in classes else k for c, k in zip(r.culture, prevu)])
        sortie.append(prevu.astype("uint8"))
        sur.append((p.max(1) * 100).round().astype("uint8"))
        noms = np.array(classes)[sortie[-1]]
        culture = ~r.culture.isin(["Bâti", "Eau"])
        h = r.ha[culture].groupby(noms[culture]).sum()
        lignes.append(dict(mois=nom, **h.round(0)))
        print(nom, h.round(0).to_dict(), flush=True)
    np.savez_compressed(cfg.TRAITE / "tadla_mois.npz", classe=np.stack(sortie, 1), confiance=np.stack(sur, 1), mois=list(FINS_DE_MOIS))
    pd.DataFrame(lignes).to_csv(cfg.TABLES / "carte_surfaces_mois.csv", index=False)


if __name__ == "__main__":
    commandes = dict(serie=reunir, examen=examen, note=noter_carte, carte=carte, mois=mois)
    for nom in sys.argv[1:] or ("serie", "examen", "carte", "mois"):
        commandes[nom]()
