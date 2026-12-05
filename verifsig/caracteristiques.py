"""Lot 2 (bas niveau) — Extraction des caractéristiques par famille et cache disque.

Chaque signature prétraitée est décrite par cinq familles de descripteurs :
  - `geometrie` (15) : proportions, densité, centre de gravité, dispersion, solidité,
                       excentricité, inclinaison, composantes connexes, moments de Hu
  - `profils`   (40) : projections horizontale (20) et verticale (20) normalisées L1
  - `squelette`  (4) : longueur relative, épaisseur relative, extrémités, bifurcations
  - `hog`     (3456) : histogrammes d'orientations de gradients (contours locaux)
  - `lbp`       (80) : motifs binaires locaux uniformes autour du tracé (grille 2x4)
"""

import hashlib
from pathlib import Path

import cv2
import joblib
import numpy as np
from joblib import Parallel, delayed
from scipy import ndimage as ndi
from skimage.feature import hog, local_binary_pattern
from skimage.measure import label, regionprops
from skimage.morphology import skeletonize

from .config import DOSSIER_CACHE, FAMILLES_COMPLETES, FAMILLES_FORME, Config
from .donnees import Echantillon, lire_image
from .pretraitement import pretraiter

GROUPES = FAMILLES_COMPLETES
ENSEMBLES_FAMILLES = {
    "forme_base": FAMILLES_FORME,
    "complet": FAMILLES_COMPLETES,
    "sans_geometrie": tuple(g for g in FAMILLES_COMPLETES if g != "geometrie"),
    "sans_profils": tuple(g for g in FAMILLES_COMPLETES if g != "profils"),
    "sans_squelette": tuple(g for g in FAMILLES_COMPLETES if g != "squelette"),
    "sans_hog": tuple(g for g in FAMILLES_COMPLETES if g != "hog"),
    "sans_lbp": tuple(g for g in FAMILLES_COMPLETES if g != "lbp"),
}

# Incrémenter dès que le prétraitement ou un descripteur change afin d'invalider le cache
VERSION = 2


def geometrie(recadree: np.ndarray) -> np.ndarray:
    h, w = recadree.shape
    n = float(recadree.sum())
    ys, xs = np.nonzero(recadree)
    region = regionprops(recadree.astype(np.uint8))[0]
    hu = cv2.HuMoments(cv2.moments(recadree.astype(np.uint8), binaryImage=True)).ravel()
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-12)
    composantes = label(recadree, connectivity=2).max()
    return np.array([
        np.log(w / h),                       # 0 : allongement logarithmique
        n / (h * w),                         # 1 : densité d'encre dans la boîte
        xs.mean() / w,                       # 2 : centre de gravité horizontal
        ys.mean() / h,                       # 3 : centre de gravité vertical
        xs.std() / w,                        # 4 : dispersion horizontale
        ys.std() / h,                        # 5 : dispersion verticale
        region.solidity,                     # 6 : solidité (aire / enveloppe convexe)
        region.eccentricity,                 # 7 : excentricité de l'ellipse d'inertie
        np.sin(2 * region.orientation),      # 8 : inclinaison (composante sin)
        np.cos(2 * region.orientation),      # 9 : inclinaison (composante cos)
        np.log1p(composantes),               # 10 : log(1 + nombre de traits disjoints)
        *hu[:4],                             # 11..14 : 4 premiers moments de Hu
    ], dtype=np.float32)


def profils(normalisee: np.ndarray, n_bandes: int = 20) -> np.ndarray:
    resultat = []
    for axe in (0, 1):
        projection = normalisee.sum(axis=axe).astype(float)
        bandes = np.array([b.mean() for b in np.array_split(projection, n_bandes)])
        resultat.append(bandes / (bandes.sum() + 1e-9))
    return np.concatenate(resultat).astype(np.float32)


def extraire_carte_squelette(masque: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Renvoie (squelette, masque_extremites, masque_intersections) sans la bordure de padding."""
    sq_pad = skeletonize(np.pad(masque, 1))
    voisins = ndi.convolve(sq_pad.astype(np.uint8), np.ones((3, 3), np.uint8), mode="constant") - sq_pad
    sq = sq_pad[1:-1, 1:-1]
    v = voisins[1:-1, 1:-1]
    return sq, (sq & (v == 1)), (sq & (v >= 3))


def squelette(recadree: np.ndarray) -> np.ndarray:
    sq, extremites_map, intersections_map = extraire_carte_squelette(recadree)
    longueur = float(sq.sum())
    extremites = float(extremites_map.sum())
    intersections = float(label(intersections_map, connectivity=2).max())
    diagonale = float(np.hypot(*recadree.shape))
    echelle = max(longueur, 1.0)
    return np.array([
        longueur / diagonale,                        # longueur relative du tracé
        recadree.sum() / echelle / diagonale * 100,  # épaisseur moyenne relative
        100.0 * extremites / echelle,                # densité de points terminaux
        100.0 * intersections / echelle,             # densité d'intersections
    ], dtype=np.float32)


def histogrammes_gradients(normalisee: np.ndarray, avec_image: bool = False):
    lissee = cv2.GaussianBlur(normalisee.astype(np.float32), (0, 0), 1.0)
    if avec_image:
        vecteur, carte = hog(
            lissee, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2),
            block_norm="L2-Hys", feature_vector=True, visualize=True,
        )
        return vecteur.astype(np.float32), carte.astype(np.float32)
    return hog(
        lissee, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2),
        block_norm="L2-Hys", feature_vector=True,
    ).astype(np.float32)


def motifs_binaires_locaux(normalisee: np.ndarray, grille: tuple[int, int] = (2, 4)) -> np.ndarray:
    lissee = cv2.GaussianBlur(normalisee.astype(np.float32), (0, 0), 1.0)
    codes = local_binary_pattern((lissee * 255).astype(np.uint8), P=8, R=1, method="uniform")
    # Restriction aux pixels voisins du tracé pour que le fond blanc ne domine pas
    zone = ndi.binary_dilation(normalisee, iterations=2)
    histogrammes = []
    for bande_codes, bande_zone in zip(
        np.array_split(codes, grille[0]), np.array_split(zone, grille[0])
    ):
        for c, z in zip(
            np.array_split(bande_codes, grille[1], axis=1),
            np.array_split(bande_zone, grille[1], axis=1),
        ):
            h = np.bincount(c[z].astype(int), minlength=10).astype(float)
            histogrammes.append(h / (h.sum() + 1e-9))
    return np.concatenate(histogrammes).astype(np.float32)


def decrire(image: np.ndarray, config: Config = Config()) -> dict[str, np.ndarray]:
    """Prétraite une image et renvoie ses 5 vecteurs de mesures + l'image normalisée."""
    sig = pretraiter(image, config)
    return {
        "geometrie": geometrie(sig.recadree),
        "profils": profils(sig.normalisee),
        "squelette": squelette(sig.recadree),
        "hog": histogrammes_gradients(sig.normalisee),
        "lbp": motifs_binaires_locaux(sig.normalisee),
        "image": sig.normalisee,
    }


def _decrire_fichier(chemin: Path, config: Config) -> dict[str, np.ndarray]:
    try:
        return decrire(lire_image(chemin), config)
    except ValueError as erreur:
        raise ValueError(f"{chemin} : {erreur}") from erreur


def chemin_cache_caracteristiques(echantillons: list[Echantillon], config: Config = Config()) -> Path:
    """Calcule le chemin déterministe du fichier de cache disque SHA-1."""
    empreinte = hashlib.sha1()
    empreinte.update(
        f"{VERSION}|{config.hauteur}|{config.largeur}|{config.marge}|"
        f"{config.taille_filtre_median}|{config.aire_min_composante}".encode()
    )
    for e in echantillons:
        etat = Path(e.chemin).stat()
        empreinte.update(f"{e.chemin}|{etat.st_size}|{etat.st_mtime_ns}".encode())
    return DOSSIER_CACHE / f"caracteristiques_{empreinte.hexdigest()[:16]}.joblib"


def extraire(echantillons: list[Echantillon], config: Config = Config(),
             cache: bool = True, n_jobs: int = -1) -> list[dict[str, np.ndarray]]:
    """Extrait les caractéristiques de tous les échantillons avec mise en cache sur disque."""
    fichier = chemin_cache_caracteristiques(echantillons, config)
    if cache and fichier.exists():
        return joblib.load(fichier)

    representations = Parallel(n_jobs=n_jobs)(
        delayed(_decrire_fichier)(e.chemin, config) for e in echantillons
    )
    if cache:
        fichier.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(representations, fichier, compress=3)
    return representations
