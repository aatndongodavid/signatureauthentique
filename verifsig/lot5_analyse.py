"""Façade explicite du Lot 5 — Analyse des erreurs, signataires difficiles et planches.

Responsable plan d'action : Patrick (relecture croisée : Martha).
"""

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .analyse import analyser
from .donnees import Echantillon
from .evaluation import Resultats


@dataclass
class SortieLot5:
    modele_analyse: str
    tableau_signataires: pd.DataFrame
    statistiques: dict
    dossier_lot5: Path | None


def executer_lot5(resultats: Resultats, echantillons: list[Echantillon],
                  representations: list[dict],
                  dossier_sortie: Path) -> SortieLot5:
    """Analyse en profondeur les erreurs du modèle retenu et génère statistiques et planches."""
    dossier_lot5 = Path(dossier_sortie) / "lot5_analyse_erreurs"
    tableau = analyser(resultats, echantillons, representations, dossier_lot5)
    stats = json.loads((dossier_lot5 / "statistiques_erreurs.json").read_text(encoding="utf-8"))
    return SortieLot5(
        modele_analyse=resultats.modele,
        tableau_signataires=tableau,
        statistiques=stats,
        dossier_lot5=dossier_lot5,
    )
