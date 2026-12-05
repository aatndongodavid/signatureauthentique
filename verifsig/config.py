"""Chemins et paramètres centralisés du projet (Thème 5 — Groupe G5)."""

from dataclasses import dataclass
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
DOSSIER_CEDAR = RACINE / "data" / "raw" / "CEDAR"
DOSSIER_SYNTHETIQUE = RACINE / "data" / "synthetique"
DOSSIER_MOCK = RACINE / "data" / "mock" / "CEDAR_mock"
DOSSIER_CACHE = RACINE / "data" / "processed"
DOSSIER_SORTIES = RACINE / "outputs"

# Emplacements candidats inspectés automatiquement lors de la détection souple de CEDAR
DOSSIERS_CANDIDATS_CEDAR = (
    RACINE / "data" / "raw" / "CEDAR",
    RACINE / "data" / "CEDAR",
    RACINE / "data" / "raw" / "signatures",
    RACINE / "data" / "signatures",
    RACINE / "CEDAR",
    RACINE / "signatures",
)

FAMILLES_FORME = ("geometrie", "profils", "squelette")
FAMILLES_COMPLETES = ("geometrie", "profils", "squelette", "hog", "lbp")


@dataclass(frozen=True)
class Config:
    # Lot 1 — Prétraitement
    hauteur: int = 150              # hauteur de l'image binaire normalisée
    largeur: int = 220              # largeur de l'image binaire normalisée
    marge: int = 5                  # marge blanche (pixels) autour du tracé centré
    taille_filtre_median: int = 3   # noyau du filtre médian anti-bruit impulsif
    aire_min_composante: int = 20   # composantes connexes < 20 px supprimées

    # Lot 2 & Lot 3 — Familles de caractéristiques actives
    familles: tuple[str, ...] = FAMILLES_COMPLETES

    # Lot 3 & Lot 4 — Protocole d'évaluation sans fuite
    n_references: int = 5           # K signatures authentiques de référence par personne
    n_plis: int = 5                 # 5 plis par signataire (11 test / 44 entraînement sur CEDAR)
    n_plis_internes: int = 4        # validation croisée interne sur les 44 signataires train pour le seuil
    n_tirages: int = 3              # tirages indépendants des K références (graine fixe)
    n_aleatoires_entrainement: int = 12  # imposteurs aléatoires d'entraînement par tirage
    graine: int = 42                # graine aléatoire globale reproductible

    # Vigilance protocolaire (Règle 5)
    seuil_alerte_eer: float = 0.01  # alerte explicite si EER < 1.0 %
