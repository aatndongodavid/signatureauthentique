"""Façade explicite du Lot 2 — Extraction des caractéristiques et mise en cache.

Responsable plan d'action : Chloe (relecture croisée : David).
"""

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import figures
from .caracteristiques import GROUPES, chemin_cache_caracteristiques, extraire
from .config import Config
from .donnees import Echantillon, lire_image


@dataclass
class SortieLot2:
    representations: list[dict[str, np.ndarray]]
    dimensions: dict[str, int]
    fichier_cache: Path | None
    depuis_cache: bool
    duree_secondes: float
    tableau_familles: pd.DataFrame


def executer_lot2(echantillons: list[Echantillon], config: Config = Config(),
                  cache: bool = True, n_jobs: int = -1,
                  dossier_sortie: Path | None = None) -> SortieLot2:
    """Extrait (ou recharge du cache) les descripteurs et produit le bilan du Lot 2."""
    fichier_cache = chemin_cache_caracteristiques(echantillons, config) if cache else None
    deja_en_cache = bool(fichier_cache is not None and fichier_cache.exists())

    t0 = time.perf_counter()
    representations = extraire(echantillons, config=config, cache=cache, n_jobs=n_jobs)
    duree = time.perf_counter() - t0

    dimensions = {g: int(representations[0][g].shape[0]) for g in GROUPES}
    lignes = []
    for g in GROUPES:
        mat = np.stack([r[g] for r in representations])
        normes = np.linalg.norm(mat, axis=1)
        lignes.append({
            "famille": g,
            "dimension": int(mat.shape[1]),
            "dtype": str(mat.dtype),
            "norme_l2_moyenne": float(normes.mean()),
            "norme_l2_ecart_type": float(normes.std()),
            "valeurs_finies": bool(np.isfinite(mat).all()),
        })
    tableau = pd.DataFrame(lignes)

    if dossier_sortie is not None:
        dossier_lot2 = Path(dossier_sortie) / "lot2_caracteristiques"
        dossier_lot2.mkdir(parents=True, exist_ok=True)
        tableau.to_csv(dossier_lot2 / "familles_caracteristiques.csv", index=False, float_format="%.4f")
        contrat = {
            "n_echantillons": len(representations),
            "dimensions_par_famille": dimensions,
            "dimension_totale_brute": int(sum(dimensions.values())),
            "fichier_cache": str(fichier_cache) if fichier_cache else None,
            "depuis_cache": deja_en_cache,
            "duree_secondes": round(duree, 3),
        }
        (dossier_lot2 / "contrat_lot2.json").write_text(
            json.dumps(contrat, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        # Figure explicative sur la 1re signature authentique
        temoin = next(e for e in echantillons if e.authentique)
        figures.illustrer_descripteurs(
            lire_image(temoin.chemin), config,
            dossier_lot2 / f"illustration_descripteurs_s{temoin.signataire}_{temoin.numero}.png",
        )

    return SortieLot2(
        representations=representations,
        dimensions=dimensions,
        fichier_cache=fichier_cache,
        depuis_cache=deja_en_cache,
        duree_secondes=duree,
        tableau_familles=tableau,
    )
