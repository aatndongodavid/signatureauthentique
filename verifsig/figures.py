"""Génération de toutes les figures scientifiques des Lots 1 à 5 (matplotlib Agg)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

from .caracteristiques import extraire_carte_squelette, histogrammes_gradients, profils
from .config import Config
from .evaluation import eer, far_frr
from .pretraitement import pretraiter
from .protocole import ALEATOIRE, AUTHENTIQUE, IMITATION

COULEURS = ("#1f6feb", "#d95f02", "#1b9e77", "#e6ab02", "#7570b3")
GRIS = "#52514e"

plt.rcParams.update({
    "figure.dpi": 100,
    "savefig.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.6,
    "lines.linewidth": 2,
    "legend.frameon": False,
})


def _enregistrer(fig, chemin: Path | str) -> None:
    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(chemin)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Lot 1 — Prétraitement et contrôle du biais de fond
# ---------------------------------------------------------------------------

def etapes_pretraitement(image: np.ndarray, sig, chemin: Path | str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    for ax, donnees, titre in zip(
        axes,
        (image, ~sig.recadree, ~sig.normalisee),
        ("Scan d'origine", "Binarisée et recadrée", "Normalisée (150 x 220)"),
    ):
        ax.imshow(donnees, cmap="gray")
        ax.set_title(titre)
        ax.axis("off")
    _enregistrer(fig, chemin)


def etapes_pretraitement_detaillees(etapes, chemin: Path | str) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.2))
    panneaux = [
        (etapes.originale, "1. Scan brut (gris)"),
        (etapes.debruitee, "2. Filtre médian 3x3"),
        (~etapes.binarisee, "3. Seuillage d'Otsu"),
        (~etapes.nettoyee, "4. Suppression taches (<20 px)"),
        (~etapes.recadree, "5. Boîte englobante d'encre"),
        (~etapes.normalisee, "6. Normalisée (150 x 220)"),
    ]
    for ax, (img, titre) in zip(axes.ravel(), panneaux):
        ax.imshow(img, cmap="gray")
        ax.set_title(titre, fontsize=9.5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for bord in ax.spines.values():
            bord.set_visible(True)
            bord.set_color("#d0cfc8")
    _enregistrer(fig, chemin)


def biais_fond_avant_apres(audit: dict, chemin: Path | str) -> None:
    """Compare les niveaux de gris du fond brut (auth vs forg) et la neutralisation post-Otsu."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))

    a = np.asarray(audit.get("valeurs_brutes_auth", []), dtype=float)
    f = np.asarray(audit.get("valeurs_brutes_forg", []), dtype=float)
    ax0 = axes[0]
    if a.size and f.size:
        bornes = np.linspace(min(a.min(), f.min()) - 2, max(a.max(), f.max()) + 2, 30)
        ax0.hist(a, bins=bornes, density=True, histtype="step", linewidth=2,
                 color=COULEURS[0], label=f"Authentiques (moy={a.mean():.1f})")
        ax0.hist(f, bins=bornes, density=True, histtype="step", linewidth=2, linestyle="--",
                 color=COULEURS[1], label=f"Imitations (moy={f.mean():.1f})")
        ax0.legend(fontsize=8.5)
    ax0.set(
        xlabel="Intensité médiane du cadre de fond (0-255)",
        ylabel="Densité",
        title=f"Avant Lot 1 : fond brut (d de Cohen = {audit['cohen_d_fond_brut']:.2f})",
    )

    ax1 = axes[1]
    categories = ["Écart normalisé\nfond brut (d)", "Bruit résiduel marge\naprès Lot 1", "Défaut d'invariance\nchangement de fond"]
    valeurs = [
        audit["cohen_d_fond_brut"],
        audit["bruit_marge_apres_lot1"],
        1.0 - audit["taux_invariance_changement_fond"],
    ]
    couleurs_barres = [COULEURS[1] if audit["biais_fond_brut_detecte"] else COULEURS[0], COULEURS[2], COULEURS[2]]
    barres = ax1.bar(categories, valeurs, color=couleurs_barres, width=0.52)
    for b, v in zip(barres, valeurs):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", fontsize=8.5)
    ax1.set_ylim(0, max(0.5, max(valeurs) * 1.25))
    ax1.set_ylabel("Amplitude")
    ax1.set_title("Après Lot 1 : neutralisation du biais de fond")
    ax1.grid(axis="x", visible=False)
    _enregistrer(fig, chemin)


# ---------------------------------------------------------------------------
# Lot 2 — Figures explicatives des caractéristiques
# ---------------------------------------------------------------------------

def illustrer_descripteurs(image: np.ndarray, config: Config, chemin: Path | str) -> None:
    """Visualise l'image normalisée, ses projections, son squelette topologique et sa carte HOG."""
    sig = pretraiter(image, config)
    proj = profils(sig.normalisee, n_bandes=20)
    sq, extremites, intersections = extraire_carte_squelette(sig.normalisee)
    _, carte_hog = histogrammes_gradients(sig.normalisee, avec_image=True)

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8))

    axes[0, 0].imshow(~sig.normalisee, cmap="gray", vmin=0, vmax=1)
    axes[0, 0].set_title("1. Signature binaire normalisée (150 x 220)")
    axes[0, 0].axis("off")

    axes[0, 1].bar(np.arange(20) - 0.18, proj[:20], width=0.36, color=COULEURS[0], label="Verticale (colonnes)")
    axes[0, 1].bar(np.arange(20) + 0.18, proj[20:], width=0.36, color=COULEURS[1], label="Horizontale (lignes)")
    axes[0, 1].set(xlabel="Indice de bande (1..20)", ylabel="Proportion d'encre",
                   title="2. Profils de projection normalisés")
    axes[0, 1].legend(fontsize=8.5)

    axes[1, 0].imshow(~sq, cmap="gray", vmin=0, vmax=1)
    ey, ex = np.nonzero(extremites)
    iy, ix = np.nonzero(intersections)
    if ex.size:
        axes[1, 0].scatter(ex, ey, s=14, c=COULEURS[0], label=f"Extrémités ({ex.size})")
    if ix.size:
        axes[1, 0].scatter(ix, iy, s=18, c=COULEURS[1], marker="x", label=f"Pixels carrefours ({ix.size})")
    axes[1, 0].set_title("3. Squelette 1-pixel, extrémités et carrefours")
    axes[1, 0].legend(loc="lower right", fontsize=8)
    axes[1, 0].axis("off")

    axes[1, 1].imshow(carte_hog, cmap="magma")
    axes[1, 1].set_title("4. Orientations locales de gradients (HOG)")
    axes[1, 1].axis("off")

    _enregistrer(fig, chemin)


# ---------------------------------------------------------------------------
# Lot 4 — Courbes ROC, FAR/FRR, distributions, sensibilité à K et ablations
# ---------------------------------------------------------------------------

def courbes_roc(liste_resultats, chemin: Path | str) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    for r, couleur, style in zip(liste_resultats, COULEURS, ("-", "--", "-.", ":", "-")):
        m = r.masque()
        cibles, scores = r.cibles()[m], r.scores[m]
        fpr, tpr, _ = roc_curve(cibles, scores)
        mesures = r.mesures()
        ax.plot(
            fpr, tpr, color=couleur, linestyle=style,
            label=f"{r.modele} : AUC {mesures['AUC']:.3f}, EER {mesures['EER']:.1%}",
        )
        taux = eer(cibles, scores)[0]
        ax.plot(taux, 1 - taux, "o", color=couleur, markersize=8,
                markeredgecolor="white", markeredgewidth=2)
    ax.plot([0, 1], [0, 1], color=GRIS, linewidth=1, alpha=0.5)
    ax.plot([0, 0.5], [1, 0.5], color=GRIS, linewidth=1, linestyle=":", alpha=0.6)
    ax.text(0.52, 0.46, "FAR = FRR", color=GRIS, fontsize=8)
    ax.set(
        xlabel="Taux de fausses acceptations (FAR)",
        ylabel="Taux de vraies acceptations (1 - FRR)",
        title="Courbe ROC sur imitations qualifiées (5 plis par signataire)",
        xlim=(-0.01, 1),
        ylim=(0, 1.01),
    )
    ax.set_aspect("equal")
    ax.legend(loc="lower right", fontsize=8.5)
    _enregistrer(fig, chemin)


def far_frr_selon_seuil(resultats, chemin: Path | str) -> None:
    m = resultats.masque()
    cibles, scores = resultats.cibles()[m], resultats.scores[m]
    bas, haut = np.quantile(scores, [0.002, 0.998])
    if bas == haut:
        bas, haut = bas - 1.0, haut + 1.0
    seuils = np.linspace(bas, haut, 400)
    taux = np.array([far_frr(cibles, scores, s) for s in seuils])
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(seuils, taux[:, 0], color=COULEURS[0], label="FAR (imitations acceptées)")
    ax.plot(seuils, taux[:, 1], color=COULEURS[1], linestyle="--",
            label="FRR (authentiques rejetées)")
    ax.axvline(0, color=GRIS, linewidth=1)
    ax.text(0, 1.01, " seuil calibré (train)", color=GRIS, fontsize=8, va="bottom")
    ax.set(xlabel="Seuil de décision (score recentré sur seuil train)", ylabel="Taux d'erreur", ylim=(0, 1))
    ax.set_title(f"FAR et FRR selon le seuil — modèle {resultats.modele}", pad=16)
    ax.legend(loc="center right")
    _enregistrer(fig, chemin)


def distribution_scores(resultats, chemin: Path | str) -> None:
    types = np.array([e.type for e in resultats.essais])
    bas, haut = np.quantile(resultats.scores, [0.002, 0.998])
    if bas == haut:
        bas, haut = bas - 1.0, haut + 1.0
    classes = np.linspace(bas, haut, 60)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for type_, nom, couleur, style in (
        (AUTHENTIQUE, "authentiques", COULEURS[0], "-"),
        (IMITATION, "imitations qualifiées", COULEURS[1], "--"),
        (ALEATOIRE, "autres personnes", COULEURS[2], "-."),
    ):
        valeurs = resultats.scores[types == type_]
        if valeurs.size:
            ax.hist(np.clip(valeurs, bas, haut), bins=classes, density=True,
                    histtype="step", linewidth=2, linestyle=style, color=couleur, label=nom)
    ax.axvline(0, color=GRIS, linewidth=1)
    ax.set(
        xlabel="Score recentré (acceptée si >= 0)",
        ylabel="Densité",
        title=f"Distribution des scores hors-échantillon — modèle {resultats.modele}",
    )
    ax.legend()
    _enregistrer(fig, chemin)


def effet_nombre_references(tableau: "np.ndarray | object", chemin: Path | str) -> None:
    """Trace l'évolution de l'EER (+/- écart-type inter-plis) selon K pour chaque modèle."""
    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    for idx, (modele, sous_df) in enumerate(tableau.groupby("modele", sort=False)):
        sous_df = sous_df.sort_values("n_references")
        couleur = COULEURS[idx % len(COULEURS)]
        ax.errorbar(
            sous_df["n_references"], sous_df["EER"] * 100.0,
            yerr=sous_df["EER_ecart_type_plis"] * 100.0,
            marker="o", capsize=4, color=couleur, label=modele,
        )
    ax.set_xticks(sorted(tableau["n_references"].unique()))
    ax.set(
        xlabel="Nombre K de signatures authentiques de référence",
        ylabel="EER (%) ± écart-type sur les 5 plis",
        title="Sensibilité au nombre de références K",
    )
    ax.legend()
    _enregistrer(fig, chemin)


def ablation_familles(tableau_modele, nom_modele: str, chemin: Path | str) -> None:
    """Barres horizontales comparant l'EER des variantes de descripteurs."""
    df = tableau_modele.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.0, 0.55 * len(df) + 1.6))
    barres = ax.barh(df["variante_familles"], df["EER"] * 100.0, color=COULEURS[0], height=0.62)
    for b, v in zip(barres, df["EER"] * 100.0):
        ax.text(v + 0.25, b.get_y() + b.get_height() / 2, f"{v:.2f} %", va="center", fontsize=8.5)
    ax.set(
        xlabel="EER (%)",
        title=f"Apport des familles de caractéristiques — modèle {nom_modele}",
        xlim=(0, max(5.0, float(df["EER"].max() * 125.0))),
    )
    ax.grid(axis="y", visible=False)
    _enregistrer(fig, chemin)


# ---------------------------------------------------------------------------
# Lot 5 — Analyse des erreurs et planches visuelles requête vs références
# ---------------------------------------------------------------------------

def erreur_par_signataire(tableau, chemin: Path | str) -> None:
    trie = tableau.sort_values("EER", ascending=False)
    fig, ax = plt.subplots(figsize=(max(7.5, 0.19 * len(trie)), 4.2))
    ax.bar(range(len(trie)), trie["EER"] * 100.0, width=0.75, color=COULEURS[0])
    moy = float(trie["EER"].mean() * 100.0)
    ax.axhline(moy, color=GRIS, linewidth=1, linestyle="--")
    ax.text(len(trie) - 0.5, moy + 0.4, f"moyenne {moy:.1f} %",
            ha="right", va="bottom", color=GRIS, fontsize=8)
    ax.set_xticks(range(len(trie)), trie["signataire"], rotation=90, fontsize=6.5)
    ax.set(xlabel="Identifiant du signataire (trié par difficulté)", ylabel="EER (%)",
           title="Taux d'égale erreur par signataire")
    ax.grid(axis="x", visible=False)
    _enregistrer(fig, chemin)


def planche_erreurs(cas: list, representations: list, titre: str,
                    chemin: Path | str, echantillons: list | None = None) -> None:
    """Affiche sur chaque ligne les références authentiques puis la requête mal classée."""
    n_refs = min(4, len(cas[0][0].references))
    fig, axes = plt.subplots(
        len(cas), n_refs + 1, squeeze=False,
        figsize=(2.45 * (n_refs + 1), 1.85 * len(cas) + 0.6),
    )
    for ligne, (essai, score) in zip(axes, cas):
        indices = [*essai.references[:n_refs], essai.requete]
        for colonne, (ax, i) in enumerate(zip(ligne, indices)):
            ax.imshow(~representations[i]["image"], cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            est_requete = colonne == n_refs
            for bord in ax.spines.values():
                bord.set_visible(True)
                bord.set_color(COULEURS[1] if est_requete else "#c8c7c0")
                bord.set_linewidth(2.2 if est_requete else 1.0)
            nom_court = f" ({echantillons[i].chemin.stem})" if echantillons is not None else ""
            if est_requete:
                nature = "Auth. rejetée" if essai.type == AUTHENTIQUE else "Imit. acceptée"
                texte = f"S{essai.signataire} | {nature}\nscore {score:+.2f}{nom_court}"
            else:
                texte = f"Réf. {colonne + 1}{nom_court}"
            ax.set_title(texte, fontsize=7.5)
    fig.suptitle(titre, fontsize=11)
    _enregistrer(fig, chemin)


def comparer_requete_aux_references(images_references: list[np.ndarray],
                                    image_requete: np.ndarray,
                                    titre_verdict: str,
                                    chemin: Path | str,
                                    config: Config = Config()) -> None:
    """Outil autonome du Lot 5 : met une signature testée en regard de ses K références."""
    refs_norm = [pretraiter(img, config).normalisee for img in images_references]
    req_norm = pretraiter(image_requete, config).normalisee
    n_refs = len(refs_norm)
    fig, axes = plt.subplots(1, n_refs + 1, figsize=(2.5 * (n_refs + 1), 2.8), squeeze=False)
    for idx, (ax, img_b) in enumerate(zip(axes[0], [*refs_norm, req_norm])):
        ax.imshow(~img_b, cmap="gray", vmin=0, vmax=1)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        est_req = idx == n_refs
        for bord in ax.spines.values():
            bord.set_visible(True)
            bord.set_color(COULEURS[0] if est_req else "#c8c7c0")
            bord.set_linewidth(2.2 if est_req else 1.0)
        ax.set_title("Signature testée" if est_req else f"Référence {idx + 1}", fontsize=8.5)
    fig.suptitle(titre_verdict, fontsize=10.5)
    _enregistrer(fig, chemin)
