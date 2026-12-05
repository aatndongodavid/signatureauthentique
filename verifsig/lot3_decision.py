"""Façade explicite du Lot 3 — Modèles de décision et interprétabilité des dissimilarités.

Responsable plan d'action : David (relecture croisée : Prudencia).
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .donnees import Echantillon
from .modeles import NOMS_MODELES_COEUR, creer_modele
from .protocole import construire_essais, essais_entrainement, plis_par_signataire


@dataclass
class SortieLot3:
    noms_dissimilarites: list[str]
    dimension_comparaison: int
    poids_logistique: pd.DataFrame
    apercu_scores_pli1: dict[str, dict[str, float]]


def executer_lot3(echantillons: list[Echantillon], representations: list[dict],
                  config: Config = Config(),
                  modeles: tuple[str, ...] = NOMS_MODELES_COEUR,
                  dossier_sortie: Path | None = None) -> SortieLot3:
    """Vérifie le fonctionnement des modèles de décision sur le Pli 1 (train=44, test=11)
    et exporte les poids interprétables de la régression logistique."""
    signataires = sorted({e.signataire for e in echantillons})
    plis = plis_par_signataire(signataires, config.n_plis, config.graine)
    test_p1 = plis[0]
    train_p1 = [s for s in signataires if s not in test_p1]

    essais_tr = essais_entrainement(echantillons, train_p1, config)
    essais_te = construire_essais(echantillons, test_p1, config, avec_aleatoires=False)

    apercu: dict[str, dict[str, float]] = {}
    poids_df = pd.DataFrame()
    noms_cols: list[str] = []

    for nom in modeles:
        m = creer_modele(nom, graine=config.graine, familles=config.familles)
        m.entrainer(representations, essais_tr)
        sc = m.scores(representations, essais_te)
        cibles = np.array([e.cible for e in essais_te], dtype=bool)
        apercu[nom] = {
            "score_median_authentiques": float(np.median(sc[cibles])),
            "score_median_imitations": float(np.median(sc[~cibles])),
            "ecart_medians": float(np.median(sc[cibles]) - np.median(sc[~cibles])),
            "scores_finis": bool(np.isfinite(sc).all()),
        }
        if hasattr(m, "comparateur") and not noms_cols:
            noms_cols = m.comparateur.noms_colonnes
        if nom == "logistique":
            coefs = m.classifieur.named_steps["logisticregression"].coef_.ravel()
            poids_df = pd.DataFrame({
                "dissimilarite": m.comparateur.noms_colonnes,
                "coefficient_standardise": coefs,
                "importance_absolue": np.abs(coefs),
            }).sort_values("importance_absolue", ascending=False)

    if dossier_sortie is not None:
        dossier_lot3 = Path(dossier_sortie) / "lot3_decision"
        dossier_lot3.mkdir(parents=True, exist_ok=True)
        if not poids_df.empty:
            poids_df.to_csv(dossier_lot3 / "poids_logistique_pli1.csv", index=False, float_format="%.4f")
        contrat = {
            "n_references": config.n_references,
            "familles": list(config.familles),
            "dimension_vecteur_dissimilarite": len(noms_cols),
            "noms_dissimilarites": noms_cols,
            "signataires_entrainement_pli1": len(train_p1),
            "signataires_test_pli1": len(test_p1),
            "apercu_scores_pli1": apercu,
        }
        (dossier_lot3 / "contrat_lot3.json").write_text(
            json.dumps(contrat, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    return SortieLot3(
        noms_dissimilarites=noms_cols,
        dimension_comparaison=len(noms_cols),
        poids_logistique=poids_df,
        apercu_scores_pli1=apercu,
    )
