"""Lot 1 (bas niveau) — Prétraitement et contrôle de l'absence de biais de fond.

Chaîne : niveaux de gris -> filtre médian -> seuillage d'Otsu inversé -> suppression
des petites composantes connexes -> recadrage sur la boîte d'encre -> normalisation
isotrope dans un canevas fixe (150 x 220) avec marge blanche.

Contrôle anti-biais : vérifie le niveau de fond des scans bruts entre signatures
authentiques et imitations, et garantit qu'après binarisation le fond vaut 0 partout.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from .config import Config
from .donnees import Echantillon, lire_image


@dataclass
class SignaturePretraitee:
    recadree: np.ndarray    # booléen (H0, W0), encre = True, proportions d'origine
    normalisee: np.ndarray  # booléen (hauteur, largeur), encre = True, centrée sans déformation


@dataclass
class EtapesPretraitement:
    originale: np.ndarray   # uint8 niveaux de gris
    debruitee: np.ndarray   # uint8 après filtre médian
    binarisee: np.ndarray   # bool après Otsu inversé (encre = True)
    nettoyee: np.ndarray    # bool après suppression des petites taches
    recadree: np.ndarray    # bool boîte englobante
    normalisee: np.ndarray  # bool (hauteur, largeur)


def debruiter(image: np.ndarray, taille: int) -> np.ndarray:
    return cv2.medianBlur(image, taille) if taille > 1 else image


def binariser(image: np.ndarray) -> np.ndarray:
    """Seuillage automatique d'Otsu. L'encre (sombre) devient True, le fond False."""
    if image.min() == image.max():
        return np.zeros(image.shape, dtype=bool)
    _, masque = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return masque > 0


def supprimer_taches(masque: np.ndarray, aire_min: int) -> np.ndarray:
    """Retire les composantes connexes 8-connexes de moins de `aire_min` pixels."""
    if aire_min <= 1:
        return masque.copy()
    _, etiquettes, stats, _ = cv2.connectedComponentsWithStats(
        masque.astype(np.uint8), connectivity=8
    )
    garder = stats[:, cv2.CC_STAT_AREA] >= aire_min
    garder[0] = False  # étiquette 0 = fond
    if not garder.any():
        # Sécurité : si une signature très fine n'a que de petits traits, garder la plus grande composante
        aires = stats[1:, cv2.CC_STAT_AREA]
        if aires.size > 0 and aires.max() > 0:
            garder[1 + int(np.argmax(aires))] = True
    return garder[etiquettes]


def recadrer(masque: np.ndarray) -> np.ndarray:
    """Découpe la plus petite boîte englobante contenant toute l'encre."""
    lignes = np.flatnonzero(masque.any(axis=1))
    colonnes = np.flatnonzero(masque.any(axis=0))
    if lignes.size == 0:
        raise ValueError("Aucune encre détectée dans l'image.")
    return masque[lignes[0]:lignes[-1] + 1, colonnes[0]:colonnes[-1] + 1]


def normaliser(recadree: np.ndarray, hauteur: int, largeur: int, marge: int) -> np.ndarray:
    """Place la signature au centre d'une image binaire fixe sans déformation géométrique."""
    h, w = recadree.shape
    echelle = min((hauteur - 2 * marge) / h, (largeur - 2 * marge) / w)
    nh, nw = max(1, round(h * echelle)), max(1, round(w * echelle))
    reduite = cv2.resize(recadree.astype(np.uint8) * 255, (nw, nh), interpolation=cv2.INTER_AREA)
    toile = np.zeros((hauteur, largeur), dtype=bool)
    y, x = (hauteur - nh) // 2, (largeur - nw) // 2
    # Seuil à 25 % pour préserver les traits fins lors du sous-échantillonnage surfacique
    toile[y:y + nh, x:x + nw] = reduite > 63
    return toile


def pretraiter_detaille(image: np.ndarray, config: Config = Config()) -> EtapesPretraitement:
    """Renvoie toutes les étapes intermédiaires du Lot 1 (utile pour les figures du rapport)."""
    lisse = debruiter(image, config.taille_filtre_median)
    binaire = binariser(lisse)
    propre = supprimer_taches(binaire, config.aire_min_composante)
    recadree = recadrer(propre)
    normalisee = normaliser(recadree, config.hauteur, config.largeur, config.marge)
    return EtapesPretraitement(image, lisse, binaire, propre, recadree, normalisee)


def pretraiter(image: np.ndarray, config: Config = Config()) -> SignaturePretraitee:
    """Exécute le prétraitement complet du Lot 1."""
    lisse = debruiter(image, config.taille_filtre_median)
    masque = supprimer_taches(binariser(lisse), config.aire_min_composante)
    recadree = recadrer(masque)
    normalisee = normaliser(recadree, config.hauteur, config.largeur, config.marge)
    return SignaturePretraitee(recadree, normalisee)


def _intensite_bordure(image: np.ndarray, epaisseur: int = 5) -> float:
    """Estime le niveau de gris du fond à partir du cadre périphérique de l'image."""
    e = min(epaisseur, image.shape[0] // 4, image.shape[1] // 4)
    e = max(e, 1)
    masque_bord = np.zeros(image.shape, dtype=bool)
    masque_bord[:e, :] = True
    masque_bord[-e:, :] = True
    masque_bord[:, :e] = True
    masque_bord[:, -e:] = True
    return float(np.median(image[masque_bord]))


def auditer_biais_fond(echantillons: list[Echantillon], config: Config = Config(),
                       max_par_classe: int = 250, graine: int = 42) -> dict:
    """Contrôle quantitatif du biais de fond brut (authentiques vs imitations) et après Lot 1."""
    rng = np.random.default_rng(graine)
    auth = [e for e in echantillons if e.authentique]
    forg = [e for e in echantillons if not e.authentique]
    if len(auth) > max_par_classe:
        auth = [auth[int(i)] for i in sorted(rng.choice(len(auth), max_par_classe, replace=False))]
    if len(forg) > max_par_classe:
        forg = [forg[int(i)] for i in sorted(rng.choice(len(forg), max_par_classe, replace=False))]

    fonds_auth, fonds_forg = [], []
    fond_apres_binarisation_max = 0.0
    accords_invariance = []

    for idx, e in enumerate([*auth, *forg]):
        img = lire_image(e.chemin)
        med = _intensite_bordure(img)
        (fonds_auth if e.authentique else fonds_forg).append(med)

        if idx < 24:
            sig = pretraiter(img, config)
            # Sur l'image normalisée, la marge périphérique hors boîte d'encre doit être 100 % False (0)
            m = config.marge
            if m > 0:
                cadre_norm = np.concatenate([
                    sig.normalisee[:m, :].ravel(),
                    sig.normalisee[-m:, :].ravel(),
                    sig.normalisee[:, :m].ravel(),
                    sig.normalisee[:, -m:].ravel(),
                ])
                fond_apres_binarisation_max = max(fond_apres_binarisation_max, float(cadre_norm.mean()))

            # Test d'invariance à l'exposition du scanner : transformation affine d'illumination
            # (fond ~240 -> ~214) que le seuillage adaptatif d'Otsu doit absorber sans dégrader le masque.
            assombrie = np.clip(np.round(0.85 * img.astype(float) + 10.0), 0, 255).astype(np.uint8)
            sig_assombrie = pretraiter(assombrie, config)
            accords_invariance.append(float(np.mean(sig.normalisee == sig_assombrie.normalisee)))

    a = np.asarray(fonds_auth, dtype=float)
    f = np.asarray(fonds_forg, dtype=float)
    var_pool = np.sqrt((a.var() + f.var()) / 2.0) if (a.size and f.size) else 0.0
    # Plancher de 0.5 niveau de gris (pas de quantification uint8) si fond constant
    denom = max(float(var_pool), 0.5)
    cohen_d_brut = float(abs(a.mean() - f.mean()) / denom) if (a.size and f.size) else 0.0
    accord_moyen = float(np.mean(accords_invariance)) if accords_invariance else 1.0

    return {
        "n_authentiques_auditees": int(a.size),
        "n_imitations_auditees": int(f.size),
        "fond_brut_authentiques_moyenne": float(a.mean()) if a.size else float("nan"),
        "fond_brut_authentiques_ecart_type": float(a.std()) if a.size else float("nan"),
        "fond_brut_imitations_moyenne": float(f.mean()) if f.size else float("nan"),
        "fond_brut_imitations_ecart_type": float(f.std()) if f.size else float("nan"),
        "cohen_d_fond_brut": cohen_d_brut,
        "biais_fond_brut_detecte": bool(cohen_d_brut > 0.35),
        "bruit_marge_apres_lot1": fond_apres_binarisation_max,
        "taux_invariance_changement_fond": accord_moyen,
        "biais_fond_neutralise_apres_lot1": bool(
            fond_apres_binarisation_max == 0.0 and accord_moyen >= 0.98
        ),
        "valeurs_brutes_auth": a.tolist(),
        "valeurs_brutes_forg": f.tolist(),
    }
