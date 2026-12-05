"""Lot 3 (bas niveau) — Modèles de décision indépendants du signataire.

Interface commune :
    modele.entrainer(representations, essais_entrainement)
    modele.scores(representations, essais) -> np.ndarray (plus grand = plus authentique)

Trois modèles principaux dans le coeur du pipeline :
    1. `distance`   : baseline sans apprentissage supervisé (opposé de la distance relative moyenne)
    2. `logistique` : régression logistique régularisée sur le vecteur de dissimilarités
    3. `svm`        : SVM à noyau RBF sur le vecteur de dissimilarités
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .caracteristiques import GROUPES
from .protocole import AUTHENTIQUE

EPS = 1e-6


def distances(groupe: str, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Matrice de dissimilarité entre chaque ligne de `a` et chaque ligne de `b`."""
    x, y = a[:, None, :], b[None, :, :]
    if groupe == "hog":  # distance cosinus dans [0, 2]
        an = a / (np.linalg.norm(a, axis=1, keepdims=True) + EPS)
        bn = b / (np.linalg.norm(b, axis=1, keepdims=True) + EPS)
        return np.clip(1.0 - an @ bn.T, 0.0, 2.0)
    if groupe == "lbp":  # distance du chi-deux symétrique entre histogrammes
        return 0.5 * np.sum((x - y) ** 2 / (x + y + EPS), axis=2)
    return np.mean(np.abs(x - y), axis=2)  # L1 moyenne


class ComparateurCaracteristiques:
    """Transforme chaque essai (K références, 1 requête) en vecteur de dissimilarités."""

    A_NORMALISER = ("geometrie", "squelette")

    def __init__(self, familles: tuple[str, ...] = GROUPES):
        inconnues = set(familles) - set(GROUPES)
        if not familles or inconnues:
            raise ValueError(f"Familles invalides : {familles}. Valides : {GROUPES}")
        self.familles = tuple(familles)
        self.z_familles = tuple(g for g in self.A_NORMALISER if g in self.familles)

    @property
    def noms_colonnes(self) -> list[str]:
        noms = []
        for g in self.familles:
            noms.extend([f"{g}_min", f"{g}_moy", f"{g}_min_rel", f"{g}_moy_rel"])
        for g in self.z_familles:
            noms.append(f"z_{g}")
        return noms

    def ajuster(self, representations, essais):
        """Calibre moyenne et écart-type sur les seules signatures authentiques d'entraînement."""
        indices = sorted({
            i for e in essais for i in (*e.references, e.requete)
            if e.type == AUTHENTIQUE
        })
        self.stats_ = {}
        for g in self.A_NORMALISER:
            if g not in self.familles:
                continue
            matrice = np.stack([representations[i][g] for i in indices])
            ecart = matrice.std(axis=0)
            self.stats_[g] = (matrice.mean(axis=0), np.where(ecart > 1e-3, ecart, 1.0))
        return self

    def _matrice(self, representations, indices, groupe: str) -> np.ndarray:
        m = np.stack([representations[i][groupe] for i in indices])
        if groupe in getattr(self, "stats_", {}):
            moyenne, ecart = self.stats_[groupe]
            m = (m - moyenne) / ecart
        return m

    def transformer(self, representations, essais) -> np.ndarray:
        """Construit la matrice (N_essais, 4 * |familles| + |z_familles|) de dissimilarités."""
        blocs: dict[tuple, list[int]] = {}
        for n, e in enumerate(essais):
            blocs.setdefault(e.references, []).append(n)

        n_cols = 4 * len(self.familles) + len(self.z_familles)
        sortie = np.zeros((len(essais), n_cols), dtype=np.float32)

        for refs, positions in blocs.items():
            requetes = [essais[n].requete for n in positions]
            for k, g in enumerate(self.familles):
                r = self._matrice(representations, refs, g)
                q = self._matrice(representations, requetes, g)
                entre_refs = distances(g, r, r)
                if len(refs) > 1:
                    intra = entre_refs[~np.eye(len(refs), dtype=bool)].mean()
                else:
                    intra = 1.0
                d = distances(g, q, r)
                mini, moyenne = d.min(axis=1), d.mean(axis=1)
                sortie[positions, 4 * k:4 * k + 4] = np.stack(
                    [mini, moyenne, mini / (intra + EPS), moyenne / (intra + EPS)],
                    axis=1,
                )
            for k, g in enumerate(self.z_familles):
                r = self._matrice(representations, refs, g)
                q = self._matrice(representations, requetes, g)
                z = np.abs(q - r.mean(axis=0)) / np.maximum(r.std(axis=0), 0.25)
                sortie[positions, 4 * len(self.familles) + k] = z.mean(axis=1)
        return sortie


class ModeleDistance:
    """Baseline sans frontière apprise : opposé de la moyenne des distances relatives."""

    nom = "distance"

    def __init__(self, familles: tuple[str, ...] = GROUPES):
        self.familles = tuple(familles)

    def entrainer(self, representations, essais):
        self.comparateur = ComparateurCaracteristiques(self.familles).ajuster(representations, essais)
        return self

    def scores(self, representations, essais) -> np.ndarray:
        x = self.comparateur.transformer(representations, essais)
        relatives = x[:, 3:4 * len(self.familles):4]
        return -relatives.mean(axis=1).astype(np.float64)


class ModeleAppris:
    """Classifieur supervisé (Régression Logistique ou SVM RBF) sur les dissimilarités."""

    def __init__(self, nom: str, graine: int = 42, familles: tuple[str, ...] = GROUPES, C: float = 1.0):
        self.nom = nom
        self.familles = tuple(familles)
        if nom == "svm":
            classifieur = SVC(C=C, kernel="rbf", gamma="scale", class_weight="balanced")
        elif nom == "logistique":
            classifieur = LogisticRegression(
                C=C, max_iter=2000, class_weight="balanced", random_state=graine
            )
        else:
            raise ValueError(f"Classifieur inconnu : {nom}")
        self.classifieur = make_pipeline(StandardScaler(), classifieur)

    def entrainer(self, representations, essais):
        self.comparateur = ComparateurCaracteristiques(self.familles).ajuster(representations, essais)
        x = self.comparateur.transformer(representations, essais)
        self.classifieur.fit(x, [e.cible for e in essais])
        return self

    def scores(self, representations, essais) -> np.ndarray:
        x = self.comparateur.transformer(representations, essais)
        return self.classifieur.decision_function(x).astype(np.float64)


NOMS_MODELES_COEUR = ("distance", "logistique", "svm")
# `siamois` reste accessible uniquement hors coeur (perspectives / tests dédiés)
NOMS_MODELES = ("distance", "logistique", "svm", "siamois")


def creer_modele(nom: str, graine: int = 42, familles: tuple[str, ...] = GROUPES, **options):
    if nom == "distance":
        return ModeleDistance(familles=familles)
    if nom in ("logistique", "svm"):
        return ModeleAppris(nom, graine=graine, familles=familles, **options)
    if nom == "siamois":
        from .siamois import ModeleSiamois
        return ModeleSiamois(graine=graine, **options)
    raise ValueError(f"Modèle inconnu : {nom}. Modèles du coeur : {', '.join(NOMS_MODELES_COEUR)}")
