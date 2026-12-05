"""Façade explicite du Lot 1 — Données, Prétraitement & Contrôle du biais de fond.

Responsable plan d'action : Martha (relecture croisée : Chloe).
"""

import json
from dataclasses import dataclass
from pathlib import Path

from . import figures
from .config import Config
from .donnees import Echantillon, indexer, lire_image, resumer
from .pretraitement import SignaturePretraitee, auditer_biais_fond, pretraiter, pretraiter_detaille


@dataclass
class SortieLot1:
    dossier_donnees: Path
    echantillons: list[Echantillon]
    bilan_donnees: dict
    audit_fond: dict
    exemples_pretraites: list[tuple[Echantillon, SignaturePretraitee]]


def executer_lot1(dossier_donnees: Path | str | None, config: Config = Config(),
                  dossier_sortie: Path | None = None) -> SortieLot1:
    """Indexe le jeu, audite l'absence de biais de fond et génère les planches du Lot 1."""
    echantillons = indexer(dossier_donnees)
    racine_effective = Path(dossier_donnees) if dossier_donnees is not None else echantillons[0].chemin.parents[1]
    bilan = resumer(echantillons, racine_effective)
    audit = auditer_biais_fond(echantillons, config=config, graine=config.graine)

    # Échantillon témoin déterministe (première authentique et première imitation du 1er signataire)
    premier_id = bilan["ids_signataires"][0]
    temoins = [
        next(e for e in echantillons if e.signataire == premier_id and e.authentique),
        next(e for e in echantillons if e.signataire == premier_id and not e.authentique),
    ]
    exemples = [(e, pretraiter(lire_image(e.chemin), config)) for e in temoins]

    if dossier_sortie is not None:
        dossier_lot1 = Path(dossier_sortie) / "lot1_pretraitement"
        dossier_lot1.mkdir(parents=True, exist_ok=True)
        audit_export = {k: v for k, v in audit.items() if not k.startswith("valeurs_brutes_")}
        (dossier_lot1 / "bilan_donnees.json").write_text(
            json.dumps(bilan, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (dossier_lot1 / "audit_biais_fond.json").write_text(
            json.dumps(audit_export, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        for e in temoins:
            img = lire_image(e.chemin)
            etapes = pretraiter_detaille(img, config)
            genre = "authentique" if e.authentique else "imitation"
            figures.etapes_pretraitement_detaillees(
                etapes, dossier_lot1 / f"etapes_{genre}_s{e.signataire}_{e.numero}.png"
            )
        figures.biais_fond_avant_apres(audit, dossier_lot1 / "controle_biais_fond.png")

    return SortieLot1(
        dossier_donnees=racine_effective,
        echantillons=echantillons,
        bilan_donnees=bilan,
        audit_fond=audit,
        exemples_pretraites=exemples,
    )
