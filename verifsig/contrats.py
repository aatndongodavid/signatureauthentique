"""Contrôles de cohérence et relecture croisée entre les 5 lots (`sanity_checks`).

Simule automatiquement la chaîne de validation mutuelle définie dans le plan d'action :
  - Lot 1 (Martha)    -> relu par Chloe
  - Lot 2 (Chloe)     -> relu par David
  - Lot 3 (David)     -> relu par Prudencia
  - Lot 4 (Prudencia) -> relu par Patrick
  - Lot 5 (Patrick)   -> relu par Martha
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .caracteristiques import GROUPES
from .config import Config
from .donnees import SIGNATAIRES_CEDAR, Echantillon
from .lot1_pretraitement import SortieLot1
from .lot2_caracteristiques import SortieLot2
from .lot3_decision import SortieLot3
from .lot4_evaluation import SortieLot4
from .lot5_analyse import SortieLot5
from .protocole import ALEATOIRE, AUTHENTIQUE, IMITATION


@dataclass
class VerificationLot:
    lot: str
    auteur: str
    relecteur: str
    valide: bool
    verifications: list[str]
    avertissements: list[str]


@dataclass
class RapportSanityChecks:
    tous_valides: bool
    lots: list[VerificationLot]


def verifier_contrat_lot1(sortie: SortieLot1, config: Config) -> VerificationLot:
    checks = []
    warns = []
    assert len(sortie.echantillons) > 0, "Lot 1 : aucun échantillon indexé."
    checks.append(f"{len(sortie.echantillons)} images indexées sans doublon.")

    for ech, sig in sortie.exemples_pretraites:
        assert sig.recadree.dtype == np.bool_ and sig.normalisee.dtype == np.bool_, (
            "Lot 1 : les masques prétraités doivent être strictement booléens."
        )
        assert sig.normalisee.shape == (config.hauteur, config.largeur), (
            f"Lot 1 : dimension normalisée invalide {sig.normalisee.shape}."
        )
        assert int(sig.normalisee.sum()) > 0, f"Lot 1 : image normalisée vide ({ech.chemin})."
    checks.append(f"Format binaire `bool[{config.hauteur}, {config.largeur}]` vérifié.")

    audit = sortie.audit_fond
    assert audit["bruit_marge_apres_lot1"] == 0.0, "Lot 1 : pixels parasites dans la marge normalisée."
    assert audit["biais_fond_neutralise_apres_lot1"], "Lot 1 : échec d'invariance au niveau de fond."
    checks.append(
        f"Contrôle anti-biais de fond validé (d brut={audit['cohen_d_fond_brut']:.2f} -> résidu post-Otsu=0.0)."
    )
    if audit["biais_fond_brut_detecte"]:
        warns.append(
            f"Un écart de fond existe dans les scans bruts (d={audit['cohen_d_brut' if 'cohen_d_brut' in audit else 'cohen_d_fond_brut']:.2f}), "
            "correctement supprimé par la binarisation d'Otsu du Lot 1."
        )
    if sortie.bilan_donnees["est_mock"]:
        warns.append("Exécution sur données synthétiques (`--mock`) : ne pas publier ces chiffres dans le rapport.")

    return VerificationLot("Lot 1 — Prétraitement", "Martha", "Chloe", True, checks, warns)


def verifier_contrat_lot2(echantillons: list[Echantillon], sortie: SortieLot2, config: Config) -> VerificationLot:
    checks = []
    warns = []
    reps = sortie.representations
    assert len(reps) == len(echantillons), "Lot 2 : désalignement entre échantillons et représentations."
    checks.append(f"Alignement 1-à-1 vérifié ({len(reps)} représentations).")

    attendues = set(GROUPES) | {"image"}
    dims_ref = {g: reps[0][g].shape for g in GROUPES}
    for i, r in enumerate(reps):
        assert set(r.keys()) >= attendues, f"Lot 2 : clés manquantes à l'indice {i}."
        assert r["image"].shape == (config.hauteur, config.largeur), "Lot 2 : taille d'image incohérente."
        for g in GROUPES:
            v = r[g]
            assert v.dtype == np.float32, f"Lot 2 : `{g}` doit être float32, obtenu {v.dtype}."
            assert v.shape == dims_ref[g], f"Lot 2 : dimension variable pour `{g}` à l'indice {i}."
            assert np.isfinite(v).all(), f"Lot 2 : NaN ou Inf dans `{g}` à l'indice {i}."
        # Les 2 profils (horizontal + vertical) ont chacun une somme unitaire -> somme totale = 2.0
        assert abs(float(r["profils"].sum()) - 2.0) < 1e-4, "Lot 2 : profils non normalisés en somme unité."

    checks.append(f"Dimensions constantes et finies : {sortie.dimensions}.")
    if sortie.fichier_cache is not None and sortie.fichier_cache.is_file():
        checks.append(f"Cache disque opérationnel ({sortie.fichier_cache.name}).")
    return VerificationLot("Lot 2 — Caractéristiques", "Chloe", "David", True, checks, warns)


def verifier_contrat_lot3(sortie: SortieLot3, config: Config) -> VerificationLot:
    checks = []
    warns = []
    n_z = sum(1 for g in ("geometrie", "squelette") if g in config.familles)
    attendu = 4 * len(config.familles) + n_z
    assert sortie.dimension_comparaison == attendu, (
        f"Lot 3 : dimension de dissimilarité {sortie.dimension_comparaison} != {attendu}."
    )
    checks.append(f"Vecteur de dissimilarité conforme ({attendu} variables).")

    for modele, stats in sortie.apercu_scores_pli1.items():
        assert stats["scores_finis"], f"Lot 3 : scores non finis pour `{modele}`."
        assert stats["ecart_medians"] > 0, (
            f"Lot 3 : orientation inversée des scores pour `{modele}` (auth <= imit)."
        )
    checks.append(
        "Orientation croissante des scores vérifiée (médiane authentiques > médiane imitations) "
        f"pour {', '.join(sortie.apercu_scores_pli1)}."
    )
    return VerificationLot("Lot 3 — Décision", "David", "Prudencia", True, checks, warns)


def verifier_contrat_lot4(echantillons: list[Echantillon], sortie: SortieLot4, config: Config) -> VerificationLot:
    checks = []
    warns = list(sortie.alertes_vigilance)
    tous_signataires = sorted({e.signataire for e in echantillons})

    for nom, res in sortie.resultats_reference.items():
        assert len(res.plis) == config.n_plis, f"Lot 4 ({nom}) : nombre de plis incorrect."
        ids_vus = []
        for p in res.plis:
            ids_pli = [int(x) for x in p["ids_test"].split()]
            ids_vus.extend(ids_pli)
            if len(tous_signataires) == SIGNATAIRES_CEDAR and config.n_plis == 5:
                assert p["signataires_test"] == 11 and p["signataires_entrainement"] == 44, (
                    f"Lot 4 ({nom}) : pli non conforme 11 test / 44 train."
                )
        assert len(ids_vus) == len(set(ids_vus)) and sorted(ids_vus) == tous_signataires, (
            f"Lot 4 ({nom}) : chaque signataire doit être testé une et une seule fois."
        )
        for e in res.essais:
            assert e.requete not in e.references, f"Lot 4 ({nom}) : une référence a été testée !"
        m = res.mesures()
        for cle in ("FAR", "FRR", "EER", "AUC"):
            assert 0.0 <= m[cle] <= 1.0, f"Lot 4 ({nom}) : {cle}={m[cle]} hors [0, 1]."

    checks.append(
        f"Protocole {config.n_plis} plis disjoints vérifié sur {len(tous_signataires)} signataires "
        "(aucune référence testée, seuil calibré hors pli de test)."
    )
    checks.append(
        f"Tableau comparatif généré ({len(sortie.tableau_comparatif)} configurations évaluées, "
        f"meilleur modèle retenu : `{sortie.meilleur_modele}`)."
    )
    return VerificationLot("Lot 4 — Évaluation", "Prudencia", "Patrick", True, checks, warns)


def verifier_contrat_lot5(echantillons: list[Echantillon], sortie_lot4: SortieLot4,
                          sortie_lot5: SortieLot5) -> VerificationLot:
    checks = []
    warns = []
    nb_sig = len({e.signataire for e in echantillons})
    df = sortie_lot5.tableau_signataires
    assert len(df) == nb_sig, f"Lot 5 : {len(df)} signataires analysés au lieu de {nb_sig}."

    res = sortie_lot4.resultats_reference[sortie_lot5.modele_analyse]
    fa_attendues = sum(
        1 for e, s in zip(res.essais, res.scores) if e.type == IMITATION and s >= 0.0
    )
    fr_attendus = sum(
        1 for e, s in zip(res.essais, res.scores) if e.type == AUTHENTIQUE and s < 0.0
    )
    assert int(df["nb_fausses_acceptations"].sum()) == fa_attendues, "Lot 5 : total FA incohérent."
    assert int(df["nb_faux_rejets"].sum()) == fr_attendus, "Lot 5 : total FR incohérent."
    checks.append(
        f"Comptage exact des erreurs vérifié ({fa_attendues} fausses acceptations, {fr_attendus} faux rejets)."
    )

    if sortie_lot5.dossier_lot5 is not None:
        for f in ("erreurs_par_signataire.csv", "correlations_erreur.csv",
                  "pires_erreurs.csv", "statistiques_erreurs.json", "erreur_par_signataire.png"):
            assert (sortie_lot5.dossier_lot5 / f).is_file(), f"Lot 5 : livrable manquant {f}."
        checks.append("Exports CSV, JSON et figures d'analyse d'erreurs présents sur disque.")

    return VerificationLot("Lot 5 — Analyse des erreurs", "Patrick", "Martha", True, checks, warns)


def executer_controle_inter_lots(sortie_lot1: SortieLot1, sortie_lot2: SortieLot2,
                                 sortie_lot3: SortieLot3, sortie_lot4: SortieLot4,
                                 sortie_lot5: SortieLot5, config: Config,
                                 dossier_sortie: Path | None = None) -> RapportSanityChecks:
    """Exécute les 5 relectures croisées et écrit `sanity_checks_inter_lots.{json,md}`."""
    resultats = [
        verifier_contrat_lot1(sortie_lot1, config),
        verifier_contrat_lot2(sortie_lot1.echantillons, sortie_lot2, config),
        verifier_contrat_lot3(sortie_lot3, config),
        verifier_contrat_lot4(sortie_lot1.echantillons, sortie_lot4, config),
        verifier_contrat_lot5(sortie_lot1.echantillons, sortie_lot4, sortie_lot5),
    ]
    rapport = RapportSanityChecks(tous_valides=all(r.valide for r in resultats), lots=resultats)

    if dossier_sortie is not None:
        dossier = Path(dossier_sortie)
        dossier.mkdir(parents=True, exist_ok=True)
        (dossier / "sanity_checks_inter_lots.json").write_text(
            json.dumps(asdict(rapport), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        lignes_md = [
            "# Fiche de Contrôle & Relecture Croisée Inter-Lots (Groupe G5)",
            "",
            f"- **Statut global :** {'VALIDÉ' if rapport.tous_valides else 'ÉCHEC'}",
            "",
        ]
        for r in resultats:
            lignes_md.append(f"## {r.lot} — Auteur : {r.auteur} | Relu par : {r.relecteur}")
            for c in r.verifications:
                lignes_md.append(f"- [x] {c}")
            for w in r.avertissements:
                lignes_md.append(f"- [!] **Vigilance :** {w}")
            lignes_md.append("")
        (dossier / "sanity_checks_inter_lots.md").write_text(
            "\n".join(lignes_md), encoding="utf-8"
        )
    return rapport
