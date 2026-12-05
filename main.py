"""Interface CLI complémentaire par sous-commandes (`python main.py --help`).

Pour exécuter d'un coup toute la chaîne reproductible des Lots 1 à 5 (avec relecture
croisée inter-lots), utiliser :
    python run_pipeline.py --mock
    python run_pipeline.py
"""

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

from verifsig import figures
from verifsig.analyse import analyser
from verifsig.caracteristiques import ENSEMBLES_FAMILLES, extraire
from verifsig.config import DOSSIER_CEDAR, DOSSIER_SORTIES, DOSSIER_SYNTHETIQUE, Config
from verifsig.donnees import detecter_dossier_cedar, indexer, lire_image, resumer
from verifsig.evaluation import validation_croisee
from verifsig.modeles import NOMS_MODELES, NOMS_MODELES_COEUR
from verifsig.pretraitement import auditer_biais_fond, pretraiter
from verifsig.synthetique import generer, generer_mock_cedar
from verifsig.systeme import Verificateur


def resoudre_dossier(args) -> Path:
    if getattr(args, "mock", False):
        return generer_mock_cedar(graine=getattr(args, "graine", 42) or 42)
    return detecter_dossier_cedar(args.data)


def charger(args):
    dossier = resoudre_dossier(args)
    args.data = dossier
    echantillons = indexer(dossier)
    bilan = resumer(echantillons, dossier)
    print(f"{bilan['signataires']} signataires, {bilan['authentiques']} authentiques, "
          f"{bilan['imitations']} imitations ({dossier})")
    if bilan["est_mock"]:
        print("MODE MOCK / SYNTHÉTIQUE : ces résultats valident le code mais ne doivent pas figurer au rapport.")
    elif not bilan["complet"]:
        print("ATTENTION : ce n'est pas le jeu CEDAR complet (55 x 24 + 24). "
              "Ces résultats ne sont pas ceux à publier.")
    return echantillons


def configuration(args, n_references=None) -> Config:
    changements = {}
    if n_references:
        changements["n_references"] = n_references
    if getattr(args, "familles", None):
        changements["familles"] = ENSEMBLES_FAMILLES[args.familles]
    for option, champ in (("plis", "n_plis"), ("plis_internes", "n_plis_internes"),
                          ("tirages", "n_tirages"), ("graine", "graine")):
        if getattr(args, option, None):
            changements[champ] = getattr(args, option)
    return replace(Config(), **changements)


def options_modele(args, nom) -> dict:
    return {"epoques": args.epoques} if nom == "siamois" and getattr(args, "epoques", None) else {}


def ecrire_resultats(resultats, config, echantillons, representations, dossier):
    dossier.mkdir(parents=True, exist_ok=True)
    mesures = resultats.mesures() | {
        "n_references": config.n_references,
        "familles": list(config.familles),
        "n_plis": config.n_plis,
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
    analyser(resultats, echantillons, representations, dossier)


def afficher(mesures):
    print(f"\nModèle {mesures['modele']} (tous les signataires, imitations volontaires)")
    print(f"  FAR (fausses acceptations)  {mesures['FAR']:7.2%}")
    print(f"  FRR (faux rejets)           {mesures['FRR']:7.2%}")
    print(f"  EER (égale erreur)          {mesures['EER']:7.2%}")
    print(f"  EER moyen par pli           {mesures['EER_moyen_plis']:7.2%} "
          f"(écart-type {mesures['EER_ecart_type_plis']:.2%})")
    print(f"  AUC                         {mesures['AUC']:7.4f}")
    if "FAR_aleatoires" in mesures:
        print(f"  FAR autres personnes        {mesures['FAR_aleatoires']:7.2%}")
    if mesures.get("alerte_eer_quasi_nul"):
        print(f"  [!] {mesures['message_alerte']}")


def cmd_donnees(args):
    echantillons = charger(args)
    audit = auditer_biais_fond(echantillons)
    print(f"Contrôle biais de fond : d brut = {audit['cohen_d_fond_brut']:.3f}, "
          f"neutralisé après Otsu = {audit['biais_fond_neutralise_apres_lot1']}")


def cmd_synthetique(args):
    dossier = generer(args.sortie, args.signataires, args.par_classe, n_jobs=-1)
    print(f"Jeu synthétique créé dans {dossier} (pour tester le code uniquement).")


def cmd_apercu(args):
    image = lire_image(args.image)
    sortie = DOSSIER_SORTIES / f"apercu_{Path(args.image).stem}.png"
    figures.etapes_pretraitement(image, pretraiter(image), sortie)
    print(f"Figure écrite : {sortie}")


def cmd_evaluer(args):
    echantillons = charger(args)
    config = configuration(args, args.references)
    representations = extraire(echantillons, config)
    resultats = validation_croisee(
        args.modele, echantillons, representations, config, options_modele(args, args.modele)
    )
    dossier = (
        DOSSIER_SORTIES / Path(args.data).name / f"evaluation_{args.modele}_{config.n_references}ref"
    )
    ecrire_resultats(resultats, config, echantillons, representations, dossier)
    afficher(resultats.mesures())
    print(f"\nTableaux et figures : {dossier}")


def cmd_comparer(args):
    echantillons = charger(args)
    cfg_base = configuration(args)
    representations = extraire(echantillons, cfg_base)
    dossier = DOSSIER_SORTIES / Path(args.data).name / "comparaison"
    lignes = []
    for k in args.references:
        config = configuration(args, k)
        groupe = []
        for nom in args.modeles:
            print(f"\n== {nom}, {k} références")
            r = validation_croisee(
                nom, echantillons, representations, config, options_modele(args, nom)
            )
            ecrire_resultats(r, config, echantillons, representations, dossier / f"{nom}_{k}ref")
            groupe.append(r)
            lignes.append({"n_references": k} | r.mesures())
        figures.courbes_roc(groupe, dossier / f"roc_{k}ref.png")
    tableau = pd.DataFrame(lignes)
    tableau.to_csv(dossier / "comparaison.csv", index=False, float_format="%.4f")
    print("\n" + tableau[["n_references", "modele", "FAR", "FRR", "EER", "AUC"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nTableaux et figures : {dossier}")


def cmd_entrainer(args):
    echantillons = charger(args)
    systeme = Verificateur.entrainer(
        echantillons, args.modele, configuration(args, args.references),
        options_modele(args, args.modele),
    )
    sortie = Path(
        args.sortie or DOSSIER_SORTIES / "modeles" / f"{Path(args.data).name}_{args.modele}.joblib"
    )
    systeme.sauvegarder(sortie)
    print(f"Système entraîné et enregistré : {sortie}")


def cmd_verifier(args):
    systeme = Verificateur.charger(args.systeme)
    decision = systeme.verifier(args.references, args.requete)
    print(decision)
    if args.figure:
        imgs_ref = [lire_image(p) for p in args.references]
        img_req = lire_image(args.requete)
        figures.comparer_requete_aux_references(
            imgs_ref, img_req, str(decision), args.figure, systeme.config
        )
        print(f"Planche comparative enregistrée : {args.figure}")


def analyseur() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Vérification de signatures manuscrites (Groupe G5).")
    sous = p.add_subparsers(dest="commande", required=True)

    def commande(nom, fonction, aide, avec_donnees=True):
        c = sous.add_parser(nom, help=aide, description=aide)
        c.set_defaults(fonction=fonction)
        if avec_donnees:
            c.add_argument("--data", type=Path, default=DOSSIER_CEDAR,
                           help="dossier des signatures (détection souple si absent)")
            c.add_argument("--mock", action="store_true",
                           help="utiliser le jeu synthétique déterministe à 55 signataires")
        return c

    def reglages(c):
        c.add_argument("--familles", choices=tuple(ENSEMBLES_FAMILLES),
                       help="sous-ensemble de familles de caractéristiques")
        c.add_argument("--plis", type=int, help="plis de validation croisée (défaut 5)")
        c.add_argument("--plis-internes", type=int,
                       help="plis internes pour le choix du seuil (défaut 4)")
        c.add_argument("--tirages", type=int, help="tirages des références (défaut 3)")
        c.add_argument("--graine", type=int, help="graine aléatoire (défaut 42)")
        c.add_argument("--epoques", type=int, help="époques du réseau siamois optionnel")

    commande("donnees", cmd_donnees, "vérifier le jeu de données et le biais de fond")

    c = commande("synthetique", cmd_synthetique, "créer de fausses données de test", False)
    c.add_argument("--sortie", type=Path, default=DOSSIER_SYNTHETIQUE)
    c.add_argument("--signataires", type=int, default=10)
    c.add_argument("--par-classe", type=int, default=12)

    c = commande("apercu", cmd_apercu, "montrer le prétraitement d'une image", False)
    c.add_argument("image", type=Path)

    c = commande("evaluer", cmd_evaluer, "évaluer un modèle (FAR, FRR, EER, ROC)")
    c.add_argument("--modele", choices=NOMS_MODELES, default="svm")
    c.add_argument("--references", type=int, help="signatures de référence (défaut 5)")
    reglages(c)

    c = commande("comparer", cmd_comparer, "comparer modèles et nombres de références")
    c.add_argument("--modeles", nargs="+", choices=NOMS_MODELES, default=list(NOMS_MODELES_COEUR))
    c.add_argument("--references", nargs="+", type=int, default=[3, 5, 10])
    reglages(c)

    c = commande("entrainer", cmd_entrainer, "entraîner et enregistrer le système final")
    c.add_argument("--modele", choices=NOMS_MODELES, default="svm")
    c.add_argument("--references", type=int)
    c.add_argument("--sortie", type=Path)
    reglages(c)

    c = commande("verifier", cmd_verifier, "vérifier une nouvelle signature", False)
    c.add_argument("--systeme", type=Path, required=True, help="fichier .joblib entraîné")
    c.add_argument("--references", nargs="+", type=Path, required=True)
    c.add_argument("--requete", type=Path, required=True)
    c.add_argument("--figure", type=Path, help="enregistrer une planche requête vs références")
    return p


def main(argv=None):
    args = analyseur().parse_args(argv)
    try:
        args.fonction(args)
    except (FileNotFoundError, ValueError) as erreur:
        sys.exit(f"Erreur : {erreur}")


if __name__ == "__main__":
    main()
