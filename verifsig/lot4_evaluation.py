"""Façade explicite du Lot 4 — Évaluation comparative (modèles, K=3/5/10, ablations).

Responsable plan d'action : Prudencia (relecture croisée : Patrick).
"""

import json
from dataclasses import dataclass, replace
from pathlib import Path

import pandas as pd

from . import figures
from .caracteristiques import ENSEMBLES_FAMILLES
from .config import Config
from .donnees import Echantillon
from .evaluation import Resultats, validation_croisee
from .modeles import NOMS_MODELES_COEUR


@dataclass
class SortieLot4:
    resultats_reference: dict[str, Resultats]     # résultats K=5 (ou K principal) par modèle
    meilleur_modele: str
    tableau_comparatif: pd.DataFrame              # modèles x valeurs de K
    tableau_ablation: pd.DataFrame | None         # comparaison des familles de descripteurs
    alertes_vigilance: list[str]


def exporter_evaluation_unitaire(resultats: Resultats, config: Config,
                                 echantillons: list[Echantillon], dossier: Path) -> dict:
    """Écrit `mesures.json`, `plis.csv`, `scores.csv`, `roc.png`, `far_frr.png`, `distributions.png`."""
    dossier.mkdir(parents=True, exist_ok=True)
    mesures = resultats.mesures() | {
        "n_references": config.n_references,
        "familles": list(config.familles),
        "n_plis": config.n_plis,
        "n_plis_internes": config.n_plis_internes,
        "n_tirages": config.n_tirages,
        "graine": config.graine,
        "signataires": len({e.signataire for e in echantillons}),
    }
    (dossier / "mesures.json").write_text(
        json.dumps(mesures, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    pd.DataFrame(resultats.plis).to_csv(dossier / "plis.csv", index=False, float_format="%.4f")
    pd.DataFrame([
        {
            "signataire": e.signataire,
            "tirage": e.tirage,
            "type": e.type,
            "requete": echantillons[e.requete].chemin.name,
            "score": float(s),
            "accepte": int(s >= 0),
        }
        for e, s in zip(resultats.essais, resultats.scores)
    ]).to_csv(dossier / "scores.csv", index=False, float_format="%.5f")

    figures.courbes_roc([resultats], dossier / "roc.png")
    figures.far_frr_selon_seuil(resultats, dossier / "far_frr.png")
    figures.distribution_scores(resultats, dossier / "distributions.png")
    return mesures


def executer_lot4(echantillons: list[Echantillon], representations: list[dict],
                  config: Config = Config(),
                  modeles: tuple[str, ...] = NOMS_MODELES_COEUR,
                  valeurs_k: tuple[int, ...] = (3, 5, 10),
                  avec_ablation: bool = True,
                  dossier_sortie: Path | None = None,
                  journal=print) -> SortieLot4:
    """Exécute la campagne complète d'évaluation du Lot 4 et exporte tableaux et courbes."""
    dossier_lot4 = Path(dossier_sortie) / "lot4_evaluation" if dossier_sortie else None
    if dossier_lot4:
        dossier_lot4.mkdir(parents=True, exist_ok=True)

    k_principal = config.n_references if config.n_references in valeurs_k else valeurs_k[0]
    resultats_k_principal: dict[str, Resultats] = {}
    lignes_comparaison = []
    alertes: list[str] = []

    for k in valeurs_k:
        cfg_k = replace(config, n_references=k)
        groupe_roc = []
        for nom in modeles:
            journal(f"\n[Lot 4] Modèle `{nom}` | K={k} références | familles={','.join(cfg_k.familles)}")
            res = validation_croisee(nom, echantillons, representations, cfg_k, journal=journal)
            mesures = res.mesures()
            if mesures["alerte_eer_quasi_nul"]:
                alertes.append(f"{nom} (K={k}) : {mesures['message_alerte']}")

            if dossier_lot4:
                exporter_evaluation_unitaire(
                    res, cfg_k, echantillons, dossier_lot4 / f"{nom}_{k}ref"
                )
            groupe_roc.append(res)
            if k == k_principal:
                resultats_k_principal[nom] = res
            lignes_comparaison.append({
                "n_references": k,
                "familles": "+".join(cfg_k.familles),
                **{cle: val for cle, val in mesures.items() if cle != "message_alerte"},
            })

        if dossier_lot4 and groupe_roc:
            figures.courbes_roc(groupe_roc, dossier_lot4 / f"roc_comparaison_{k}ref.png")

    tableau_comp = pd.DataFrame(lignes_comparaison)
    if dossier_lot4 and not tableau_comp.empty:
        tableau_comp.to_csv(dossier_lot4 / "comparaison_modeles_k.csv", index=False, float_format="%.4f")
        if len(valeurs_k) > 1:
            figures.effet_nombre_references(tableau_comp, dossier_lot4 / "effet_k_references.png")

    # Sélection du meilleur modèle à K principal (critère : EER minimal sur les plis)
    meilleur = min(resultats_k_principal, key=lambda m: resultats_k_principal[m].mesures()["EER"])

    # Étude progressive et d'ablation des familles de descripteurs (à K principal)
    tableau_ablation = None
    if avec_ablation:
        lignes_abl = []
        variantes = [
            ("forme_base (geometrie+profils+squelette)", ENSEMBLES_FAMILLES["forme_base"]),
            ("complet (+hog+lbp)", ENSEMBLES_FAMILLES["complet"]),
            ("sans_geometrie", ENSEMBLES_FAMILLES["sans_geometrie"]),
            ("sans_profils", ENSEMBLES_FAMILLES["sans_profils"]),
            ("sans_squelette", ENSEMBLES_FAMILLES["sans_squelette"]),
            ("sans_hog", ENSEMBLES_FAMILLES["sans_hog"]),
            ("sans_lbp", ENSEMBLES_FAMILLES["sans_lbp"]),
        ]
        # On évalue baseline (`distance`) et meilleur modèle appris sur base vs complet,
        # puis l'ablation fine sur le meilleur modèle pour mesurer l'apport marginal de chaque famille.
        for libelle, fams in variantes:
            cibles_modeles = (
                sorted({"distance", meilleur}) if libelle.startswith(("forme_base", "complet"))
                else [meilleur]
            )
            for nom_m in cibles_modeles:
                journal(f"\n[Lot 4 - Ablation] `{nom_m}` | {libelle} (K={k_principal})")
                cfg_f = replace(config, n_references=k_principal, familles=fams)
                res_f = validation_croisee(nom_m, echantillons, representations, cfg_f, journal=journal)
                mes_f = res_f.mesures()
                lignes_abl.append({
                    "variante_familles": libelle,
                    "nb_familles": len(fams),
                    "modele": nom_m,
                    "n_references": k_principal,
                    "FAR": mes_f["FAR"],
                    "FRR": mes_f["FRR"],
                    "EER": mes_f["EER"],
                    "EER_ecart_type_plis": mes_f["EER_ecart_type_plis"],
                    "AUC": mes_f["AUC"],
                })
        tableau_ablation = pd.DataFrame(lignes_abl)
        if dossier_lot4:
            tableau_ablation.to_csv(
                dossier_lot4 / "ablation_familles.csv", index=False, float_format="%.4f"
            )
            figures.ablation_familles(
                tableau_ablation[tableau_ablation["modele"] == meilleur],
                meilleur,
                dossier_lot4 / f"ablation_familles_{meilleur}.png",
            )

    return SortieLot4(
        resultats_reference=resultats_k_principal,
        meilleur_modele=meilleur,
        tableau_comparatif=tableau_comp,
        tableau_ablation=tableau_ablation,
        alertes_vigilance=alertes,
    )
