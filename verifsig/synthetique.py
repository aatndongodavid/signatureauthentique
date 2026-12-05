"""Générateur déterministe de données synthétiques (`--mock`), POUR TESTER LE PIPELINE.

Avertissement méthodologique : les performances mesurées en mode `--mock` valident
uniquement le fonctionnement informatique, les contrats entre les 5 lots et l'absence
de fuite de données. Seuls les résultats sur le vrai jeu CEDAR ont valeur expérimentale.
"""

import json
from pathlib import Path

import cv2
import numpy as np
from joblib import Parallel, delayed
from scipy.interpolate import CubicSpline

from .config import DOSSIER_MOCK
from .donnees import FICHIER_MARQUEUR_MOCK, SIGNATAIRES_CEDAR, ecrire_image


def _modele_signataire(rng: np.random.Generator) -> dict:
    """Paramètres morphologiques propres à un signataire fictif."""
    traits = []
    n_traits = int(rng.integers(2, 5))
    largeur_base = float(rng.uniform(180, 420))
    hauteur_base = float(rng.uniform(55, 165))
    x0 = (500.0 - largeur_base) / 2.0
    y0 = (250.0 - hauteur_base) / 2.0
    for _ in range(n_traits):
        n = int(rng.integers(6, 12))
        x = np.sort(rng.uniform(x0, x0 + largeur_base, n))
        x += rng.normal(0, 18, n)
        y = rng.uniform(y0, y0 + hauteur_base, n)
        traits.append(np.stack([x, y], axis=1))
    return {
        "traits": traits,
        "epaisseur": int(rng.integers(2, 5)),
        "variabilite": float(rng.uniform(3.0, 6.5)),
    }


def _dessiner(modele: dict, rng: np.random.Generator, deformation: float,
              tremblement: float, decalage_fond: int = 0) -> np.ndarray:
    fond = int(np.clip(rng.integers(225, 250) + decalage_fond, 160, 254))
    image = np.full((250, 500), fond, dtype=np.uint8)
    angle = np.deg2rad(rng.normal(0, 2.0))
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    echelle = rng.normal(1.0, 0.05, 2)
    epaisseur = max(1, modele["epaisseur"] + int(rng.integers(-1, 2)))

    for points in modele["traits"]:
        bruites = points + rng.normal(0, deformation, points.shape)
        bruites = (bruites - [250, 125]) @ rotation.T * echelle + [250, 125]
        t = np.linspace(0, 1, len(bruites))
        courbe = CubicSpline(t, bruites)(np.linspace(0, 1, 220))
        courbe += rng.normal(0, tremblement, courbe.shape)
        courbe = np.clip(courbe, [4, 4], [495, 245]).astype(np.int32)
        cv2.polylines(image, [courbe], False, int(rng.integers(20, 85)), epaisseur, cv2.LINE_AA)

    bruit = rng.normal(0, 3.0, image.shape)
    # Quelques micro-poussières isolées pour solliciter le nettoyage morphologique du Lot 1
    n_poussieres = int(rng.integers(0, 4))
    for _ in range(n_poussieres):
        py, px = int(rng.integers(5, 244)), int(rng.integers(5, 494))
        image[py:py + 2, px:px + 2] = int(rng.integers(30, 90))
    return np.clip(image + bruit, 0, 255).astype(np.uint8)


def _generer_un_signataire(dossier: Path, signataire: int, n_par_classe: int, graine: int) -> None:
    rng = np.random.default_rng([graine, signataire])
    modele = _modele_signataire(rng)
    var = modele["variabilite"]
    for i in range(1, n_par_classe + 1):
        # Authentique : variabilité intra-personne naturelle, fluide
        ecrire_image(
            dossier / "full_org" / f"original_{signataire}_{i}.png",
            _dessiner(modele, rng, deformation=var, tremblement=0.20),
        )
        # Imitation qualifiée : proche de la forme cible mais déformation et tremblement accrus
        # Certaines imitations sont plus habiles que d'autres pour produire des erreurs réalistes
        habilete = float(rng.uniform(1.35, 2.4))
        ecrire_image(
            dossier / "full_forg" / f"forgeries_{signataire}_{i}.png",
            _dessiner(modele, rng, deformation=var * habilete, tremblement=0.85),
        )


def generer(dossier: Path | str, n_signataires: int = 10, n_par_classe: int = 12,
            graine: int = 0, n_jobs: int = 1) -> Path:
    """Crée un jeu synthétique déterministe avec la convention de noms CEDAR."""
    dossier = Path(dossier)
    Parallel(n_jobs=n_jobs)(
        delayed(_generer_un_signataire)(dossier, s, n_par_classe, graine)
        for s in range(1, n_signataires + 1)
    )
    marqueur = {
        "est_mock": True,
        "n_signataires": n_signataires,
        "n_par_classe": n_par_classe,
        "graine": graine,
        "avertissement": "Données synthétiques de test uniquement (aucune valeur scientifique).",
    }
    (dossier / FICHIER_MARQUEUR_MOCK).write_text(
        json.dumps(marqueur, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return dossier


def generer_mock_cedar(dossier: Path | str | None = None,
                       n_signataires: int = SIGNATAIRES_CEDAR,
                       n_par_classe: int = 16,
                       graine: int = 42,
                       forcer: bool = False) -> Path:
    """Prépare un jeu `--mock` déterministe à 55 signataires (compatible 5 plis de 11 et K=3,5,10).

    Réutilise instantanément le jeu s'il existe déjà avec les mêmes paramètres.
    """
    cible = Path(dossier) if dossier is not None else (
        DOSSIER_MOCK.parent / f"CEDAR_mock_{n_signataires}s_{n_par_classe}c_g{graine}"
    )
    fichier_meta = cible / FICHIER_MARQUEUR_MOCK
    attendu = n_signataires * n_par_classe * 2

    if not forcer and fichier_meta.is_file():
        try:
            meta = json.loads(fichier_meta.read_text(encoding="utf-8"))
            nb_png = sum(1 for _ in cible.rglob("*.png"))
            if (meta.get("n_signataires") == n_signataires
                    and meta.get("n_par_classe") == n_par_classe
                    and meta.get("graine") == graine
                    and nb_png == attendu):
                return cible
        except (OSError, ValueError):
            pass

    return generer(cible, n_signataires=n_signataires, n_par_classe=n_par_classe,
                   graine=graine, n_jobs=-1)
