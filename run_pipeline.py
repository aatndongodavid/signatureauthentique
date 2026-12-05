"""Pipeline complet et reproductible en 5 lots — Vérification de signatures CEDAR (Groupe G5).

Exemples d'utilisation :
  1. Test immédiat de bout en bout sans l'archive CEDAR (55 signataires synthétiques, 5 plis de 11) :
         python run_pipeline.py --mock

  2. Exécution scientifique complète sur CEDAR (détection souple automatique du dossier) :
         python run_pipeline.py

  3. Exécution en spécifiant explicitement le chemin vers CEDAR :
         python run_pipeline.py --data chemin/vers/CEDAR
"""

import argparse
import json
import sys
import time
from pathlib import Path

from verifsig.config import DOSSIER_SORTIES, FAMILLES_COMPLETES, FAMILLES_FORME, Config
from verifsig.contrats import executer_controle_inter_lots
from verifsig.donnees import SIGNATAIRES_CEDAR, detecter_dossier_cedar
from verifsig.lot1_pretraitement import executer_lot1
from verifsig.lot2_caracteristiques import executer_lot2
from verifsig.lot3_decision import executer_lot3
from verifsig.lot4_evaluation import executer_lot4
from verifsig.lot5_analyse import executer_lot5
from verifsig.modeles import NOMS_MODELES_COEUR
from verifsig.synthetique import generer_mock_cedar
from verifsig.systeme import Verificateur


def _titre(texte: str) -> None:
    ligne = "=" * 78
    print(f"\n{ligne}\n{texte}\n{ligne}")


def construire_analyseur() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Pipeline reproductible en 5 lots pour la vérification de signatures sur CEDAR (Groupe G5)."
    )
    p.add_argument(
        "--data", type=Path, default=None,
        help="Dossier contenant CEDAR (détecté automatiquement dans data/raw/CEDAR, data/CEDAR, etc. si omis).",
    )
    p.add_argument(
        "--mock", action="store_true",
        help="Active le mode factice rapide et déterministe (55 signataires synthétiques) pour tester les Lots 1 à 5.",
    )
    p.add_argument(
        "--mock-par-classe", type=int, default=None,
        help="Images par classe et par signataire en mode --mock (défaut : 14 pour un test rapide compatible K=3,5,10 ; mettre 24 pour imiter la volumétrie exacte de CEDAR).",
    )
    p.add_argument(
        "--sortie", type=Path, default=None,
        help="Dossier racine des sorties (défaut : outputs/CEDAR ou outputs/CEDAR_mock).",
    )
    p.add_argument(
        "--modeles", nargs="+", choices=NOMS_MODELES_COEUR,
        default=list(NOMS_MODELES_COEUR),
        help="Modèles évalués dans l'ordre (défaut : distance logistique svm).",
    )
    p.add_argument(
        "--k-values", nargs="+", type=int, default=[3, 5, 10],
        help="Nombres K de signatures de référence comparés (défaut : 3 5 10).",
    )
    p.add_argument(
        "--k-principal", type=int, default=5,
        help="Valeur de K de référence pour le Lot 5 et le modèle final (défaut : 5).",
    )
    p.add_argument(
        "--familles", choices=("complet", "forme_base"), default="complet",
        help="Jeu principal de caractéristiques : `complet` (5 familles) ou `forme_base` (sans HOG/LBP).",
    )
    p.add_argument(
        "--sans-ablation", action="store_true",
        help="Désactive l'étude d'ablation des familles de caractéristiques au Lot 4.",
    )
    p.add_argument("--plis", type=int, default=5, help="Nombre de plis par signataire (défaut : 5).")
    p.add_argument("--plis-internes", type=int, default=4, help="Plis internes pour calibrer le seuil sur le train (défaut : 4).")
    p.add_argument("--tirages", type=int, default=None, help="Tirages des K références par signataire (défaut : 3 sur CEDAR, 1 en --mock rapide).")
    p.add_argument("--graine", type=int, default=42, help="Graine aléatoire fixe (défaut : 42).")
    p.add_argument("--no-cache", action="store_true", help="Désactive le cache disque des caractéristiques.")
    p.add_argument("--n-jobs", type=int, default=-1, help="Parallélisme joblib pour l'extraction (défaut : -1).")
    return p


def executer_pipeline(args: argparse.Namespace) -> dict:
    t_debut = time.perf_counter()

    if args.mock:
        par_classe = args.mock_par_classe if args.mock_par_classe is not None else max(14, max(args.k_values) + 4)
        if par_classe <= max(args.k_values):
            raise ValueError(
                f"`--mock-par-classe` ({par_classe}) doit être strictement supérieur à K_max ({max(args.k_values)})."
            )
        dossier_donnees = generer_mock_cedar(
            n_signataires=SIGNATAIRES_CEDAR,
            n_par_classe=par_classe,
            graine=args.graine,
        )
        nom_campagne = "CEDAR_mock"
        n_tirages = args.tirages if args.tirages is not None else 1
    else:
        dossier_donnees = detecter_dossier_cedar(args.data)
        nom_campagne = "CEDAR" if not args.data else Path(args.data).name
        n_tirages = args.tirages if args.tirages is not None else 3

    dossier_sortie = Path(args.sortie) if args.sortie else (DOSSIER_SORTIES / nom_campagne)
    dossier_sortie.mkdir(parents=True, exist_ok=True)

    familles_actives = FAMILLES_COMPLETES if args.familles == "complet" else FAMILLES_FORME
    valeurs_k = tuple(sorted(set(args.k_values)))
    k_principal = args.k_principal if args.k_principal in valeurs_k else valeurs_k[0]

    config = Config(
        familles=familles_actives,
        n_references=k_principal,
        n_plis=args.plis,
        n_plis_internes=args.plis_internes,
        n_tirages=n_tirages,
        graine=args.graine,
    )

    # ------------------------------------------------------------------
    # LOT 1 — Données, Prétraitement & Contrôle du biais de fond
    # ------------------------------------------------------------------
    _titre("LOT 1 — Données, Prétraitement & Contrôle du biais de fond (Martha -> Chloe)")
    s_lot1 = executer_lot1(dossier_donnees, config=config, dossier_sortie=dossier_sortie)
    bilan = s_lot1.bilan_donnees
    audit = s_lot1.audit_fond
    print(f"Source des données     : {s_lot1.dossier_donnees}")
    print(f"Signataires détectés   : {bilan['signataires']} | Authentiques : {bilan['authentiques']} | Imitations : {bilan['imitations']}")
    if bilan["est_mock"]:
        print("[MODE MOCK ACTIF]      : Jeu synthétique déterministe de validation technique (ne pas publier dans le rapport).")
    elif not bilan["complet"]:
        print("[AVERTISSEMENT]        : Le dossier ne contient pas l'intégralité des 55 x (24 + 24) images CEDAR.")
    print(
        f"Audit biais de fond    : d de Cohen brut = {audit['cohen_d_fond_brut']:.3f} | "
        f"résidu post-Otsu = {audit['bruit_marge_apres_lot1']:.4f} | "
        f"invariance = {audit['taux_invariance_changement_fond']:.1%}"
    )

    # ------------------------------------------------------------------
    # LOT 2 — Extraction des caractéristiques & Cache disque
    # ------------------------------------------------------------------
    _titre("LOT 2 — Extraction des Caractéristiques & Cache Disque (Chloe -> David)")
    s_lot2 = executer_lot2(
        s_lot1.echantillons, config=config,
        cache=not args.no_cache, n_jobs=args.n_jobs, dossier_sortie=dossier_sortie,
    )
    source_txt = "chargé depuis le cache disque" if s_lot2.depuis_cache else "calculé et mis en cache"
    print(f"Statut d'extraction    : {source_txt} en {s_lot2.duree_secondes:.2f} s")
    print(s_lot2.tableau_familles.to_string(index=False))

    # ------------------------------------------------------------------
    # LOT 3 — Modèles de Décision & Vecteurs de Dissimilarités
    # ------------------------------------------------------------------
    _titre("LOT 3 — Modèles de Décision Indépendants du Signataire (David -> Prudencia)")
    s_lot3 = executer_lot3(
        s_lot1.echantillons, s_lot2.representations,
        config=config, modeles=tuple(args.modeles), dossier_sortie=dossier_sortie,
    )
    print(f"Vecteur de comparaison : {s_lot3.dimension_comparaison} dissimilarités (familles : {', '.join(config.familles)})")
    for nom_m, st in s_lot3.apercu_scores_pli1.items():
        print(
            f"  - {nom_m:<11} (Pli 1) : médiane auth = {st['score_median_authentiques']:+.3f} | "
            f"médiane imit = {st['score_median_imitations']:+.3f}"
        )

    # ------------------------------------------------------------------
    # LOT 4 — Évaluation stricte en 5 plis de 11 signataires
    # ------------------------------------------------------------------
    _titre("LOT 4 — Protocole 5 Plis par Signataire, ROC, EER & Comparaisons (Prudencia -> Patrick)")
    s_lot4 = executer_lot4(
        s_lot1.echantillons, s_lot2.representations,
        config=config,
        modeles=tuple(args.modeles),
        valeurs_k=valeurs_k,
        avec_ablation=not args.sans_ablation,
        dossier_sortie=dossier_sortie,
    )
    colonnes_resume = [
        "n_references", "modele", "FAR", "FRR", "EER",
        "EER_moyen_plis", "EER_ecart_type_plis", "AUC",
    ]
    if "FAR_aleatoires" in s_lot4.tableau_comparatif.columns:
        colonnes_resume.append("FAR_aleatoires")
    print("\nTableau récapitulatif des modèles et du nombre de références K :")
    print(
        s_lot4.tableau_comparatif[colonnes_resume].to_string(
            index=False, float_format=lambda v: f"{v:.4f}"
        )
    )
    if s_lot4.tableau_ablation is not None:
        print("\nÉtude progressive & ablation des familles de caractéristiques :")
        print(
            s_lot4.tableau_ablation[
                ["modele", "variante_familles", "FAR", "FRR", "EER", "AUC"]
            ].to_string(index=False, float_format=lambda v: f"{v:.4f}")
        )

    # ------------------------------------------------------------------
    # LOT 5 — Analyse des erreurs & Planches visuelles
    # ------------------------------------------------------------------
    _titre(f"LOT 5 — Analyse des Erreurs sur `{s_lot4.meilleur_modele}` à K={k_principal} (Patrick -> Martha)")
    res_meilleur = s_lot4.resultats_reference[s_lot4.meilleur_modele]
    s_lot5 = executer_lot5(
        res_meilleur, s_lot1.echantillons, s_lot2.representations, dossier_sortie=dossier_sortie
    )
    st5 = s_lot5.statistiques
    print(
        f"Modèle analysé         : {s_lot5.modele_analyse} (K={k_principal})\n"
        f"Fausses acceptations   : {st5['total_fausses_acceptations']} | Faux rejets : {st5['total_faux_rejets']}\n"
        f"Concentration erreurs  : {st5['nb_signataires_concentrant_50pct_erreurs']} signataire(s) concentrent >= 50 % des erreurs"
    )
    print("\n5 signataires les plus difficiles :")
    print(
        s_lot5.tableau_signataires[
            ["signataire", "EER", "FAR", "FRR", "nb_fausses_acceptations", "nb_faux_rejets"]
        ].head(5).to_string(index=False, float_format=lambda v: f"{v:.4f}")
    )

    # Entraînement et sauvegarde du vérificateur autonome final pour la démonstration
    modele_demo = Verificateur.entrainer(s_lot1.echantillons, s_lot4.meilleur_modele, config)
    chemin_modele = dossier_sortie / "modele_final" / f"verificateur_{s_lot4.meilleur_modele}_{k_principal}ref.joblib"
    modele_demo.sauvegarder(chemin_modele)

    # ------------------------------------------------------------------
    # RELECTURE CROISÉE INTER-LOTS (Sanity Checks)
    # ------------------------------------------------------------------
    _titre("CONTRÔLE & RELECTURE CROISÉE INTER-LOTS (Sanity Checks)")
    rapport_sanity = executer_controle_inter_lots(
        s_lot1, s_lot2, s_lot3, s_lot4, s_lot5, config=config, dossier_sortie=dossier_sortie
    )
    for r in rapport_sanity.lots:
        statut = "OK" if r.valide else "ECHEC"
        print(f"  [{statut}] {r.lot:<28} ({r.auteur} -> relu par {r.relecteur})")
        for w in r.avertissements:
            print(f"        [!] {w}")

    duree_totale = time.perf_counter() - t_debut
    manifeste = {
        "campagne": nom_campagne,
        "est_mock": bilan["est_mock"],
        "duree_totale_secondes": round(duree_totale, 2),
        "graine": config.graine,
        "meilleur_modele": s_lot4.meilleur_modele,
        "k_principal": k_principal,
        "sanity_checks_valides": rapport_sanity.tous_valides,
        "modele_demonstration": str(chemin_modele),
        "dossier_sortie": str(dossier_sortie),
    }
    (dossier_sortie / "manifeste_execution.json").write_text(
        json.dumps(manifeste, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nPipeline terminé avec succès en {duree_totale:.2f} s.")
    print(f"Tous les livrables (Lots 1 à 5 + fiche de relecture) sont dans : {dossier_sortie}")
    return manifeste


def main(argv=None) -> None:
    args = construire_analyseur().parse_args(argv)
    try:
        executer_pipeline(args)
    except (FileNotFoundError, ValueError, AssertionError) as erreur:
        sys.exit(f"Erreur : {erreur}")


if __name__ == "__main__":
    main()
