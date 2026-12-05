"""Lot 5 (bas niveau) — Identification des signataires difficiles, FA, FR et causes probables."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import figures
from .caracteristiques import GROUPES
from .evaluation import Resultats, eer, far_frr
from .modeles import ComparateurCaracteristiques, distances
from .protocole import AUTHENTIQUE, IMITATION


def tableau_par_signataire(resultats: Resultats, representations: list[dict]) -> pd.DataFrame:
    """Calcule EER, FAR, FRR, décomptes de FA/FR et facteurs morphologiques par signataire."""
    m = resultats.masque()
    essais = [e for e, garde in zip(resultats.essais, m) if garde]
    scores = resultats.scores[m]
    cibles = resultats.cibles()[m]
    signataires = np.array([e.signataire for e in essais])
    comparateur = ComparateurCaracteristiques().ajuster(representations, essais)

    lignes = []
    for s in np.unique(signataires):
        choix = signataires == s
        c_s, sc_s = cibles[choix], scores[choix]
        far, frr = far_frr(c_s, sc_s, 0.0)
        masque_auth = c_s.astype(bool)
        masque_forg = ~masque_auth
        nb_fr = int(np.sum(sc_s[masque_auth] < 0.0))
        nb_fa = int(np.sum(sc_s[masque_forg] >= 0.0))

        vraies = sorted({
            i for e in essais if e.signataire == s and e.type == AUTHENTIQUE
            for i in (e.requete, *e.references)
        })
        variabilite = []
        for g in GROUPES:
            x = comparateur._matrice(representations, vraies, g)
            d = distances(g, x, x)
            variabilite.append(
                float(d[~np.eye(len(x), dtype=bool)].mean()) if len(x) > 1 else 0.0
            )
        lignes.append({
            "signataire": int(s),
            "EER": eer(c_s, sc_s)[0],
            "FAR": far,
            "FRR": frr,
            "nb_essais_authentiques": int(masque_auth.sum()),
            "nb_faux_rejets": nb_fr,
            "nb_essais_imitations": int(masque_forg.sum()),
            "nb_fausses_acceptations": nb_fa,
            "nb_erreurs_totales": nb_fr + nb_fa,
            "variabilite_hog": variabilite[GROUPES.index("hog")],
            "variabilite_geometrie": variabilite[GROUPES.index("geometrie")],
            "densite_encre": float(np.mean([representations[i]["image"].mean() for i in vraies])),
            "allongement": float(np.mean([representations[i]["geometrie"][0] for i in vraies])),
        })
    return pd.DataFrame(lignes)


def pires_erreurs(resultats: Resultats, type_: str, n: int = 6) -> list[tuple]:
    """Sélectionne les `n` erreurs les plus franches sans dupliquer la même image requête."""
    candidats = [
        (e, float(s)) for e, s in zip(resultats.essais, resultats.scores)
        if e.type == type_ and ((s >= 0.0) != (type_ == AUTHENTIQUE))
    ]
    candidats.sort(key=lambda c: c[1], reverse=(type_ == IMITATION))
    vus, choisis = set(), []
    for essai, score in candidats:
        if essai.requete not in vus:
            vus.add(essai.requete)
            choisis.append((essai, score))
        if len(choisis) == n:
            break
    return choisis


def analyser(resultats: Resultats, echantillons: list, representations: list[dict],
             dossier: Path | str) -> pd.DataFrame:
    """Exporte tableaux par signataire, corrélations, bilan JSON et planches visuelles."""
    dossier = Path(dossier)
    dossier.mkdir(parents=True, exist_ok=True)

    tableau = tableau_par_signataire(resultats, representations).sort_values(
        ["EER", "nb_erreurs_totales"], ascending=False
    ).reset_index(drop=True)
    tableau.to_csv(dossier / "erreurs_par_signataire.csv", index=False, float_format="%.4f")
    figures.erreur_par_signataire(tableau, dossier / "erreur_par_signataire.png")

    facteurs = ["variabilite_hog", "variabilite_geometrie", "densite_encre", "allongement"]
    correlations = tableau[["EER", *facteurs]].rank().corr()["EER"].drop("EER")
    correlations.to_csv(
        dossier / "correlations_erreur.csv",
        header=["correlation_spearman_avec_EER"],
        index_label="facteur",
        float_format="%.3f",
    )

    lignes_cas = []
    planches_ecrites = {}
    for type_, nom_fichier, titre in (
        (IMITATION, "fausses_acceptations", f"Fausses acceptations (imitations acceptées) — {resultats.modele}"),
        (AUTHENTIQUE, "faux_rejets", f"Faux rejets (authentiques rejetées) — {resultats.modele}"),
    ):
        cas = pires_erreurs(resultats, type_, n=6)
        if cas:
            chemin_img = dossier / f"{nom_fichier}.png"
            figures.planche_erreurs(cas, representations, titre, chemin_img, echantillons=echantillons)
            planches_ecrites[nom_fichier] = str(chemin_img)
        lignes_cas += [
            {
                "erreur": nom_fichier,
                "signataire": e.signataire,
                "tirage": e.tirage,
                "score_recentre": s,
                "requete": echantillons[e.requete].chemin.name,
                "references": " ".join(echantillons[i].chemin.name for i in e.references),
            }
            for e, s in cas
        ]
    pd.DataFrame(lignes_cas).to_csv(dossier / "pires_erreurs.csv", index=False, float_format="%.3f")

    # Concentration des erreurs (combien de signataires concentrent >= 50 % des erreurs)
    total_err = int(tableau["nb_erreurs_totales"].sum())
    if total_err > 0:
        cumul = tableau.sort_values("nb_erreurs_totales", ascending=False)["nb_erreurs_totales"].cumsum()
        nb_pour_50pct = int(np.searchsorted(cumul.to_numpy(), 0.5 * total_err, side="left") + 1)
    else:
        nb_pour_50pct = 0

    bilan_erreurs = {
        "modele": resultats.modele,
        "nb_signataires": int(len(tableau)),
        "total_fausses_acceptations": int(tableau["nb_fausses_acceptations"].sum()),
        "total_faux_rejets": int(tableau["nb_faux_rejets"].sum()),
        "total_erreurs": total_err,
        "nb_signataires_sans_erreur_eer": int((tableau["EER"] == 0.0).sum()),
        "nb_signataires_concentrant_50pct_erreurs": nb_pour_50pct,
        "top5_signataires_difficiles": tableau[
            ["signataire", "EER", "FAR", "FRR", "nb_fausses_acceptations", "nb_faux_rejets"]
        ].head(5).to_dict(orient="records"),
        "correlations_spearman_eer": {k: float(v) for k, v in correlations.items()},
        "planches_generees": planches_ecrites,
    }
    (dossier / "statistiques_erreurs.json").write_text(
        json.dumps(bilan_erreurs, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return tableau
