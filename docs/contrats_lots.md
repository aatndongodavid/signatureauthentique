# Contrats d'échange inter-lots et Règles Protocolaires (Thème 5 — Groupe G5)

Ce document formalise les **contrats d'entrée/sortie** entre les 5 lots du projet ainsi que la **chaîne de relecture croisée** prévue au plan d'action, afin que chaque membre puisse exécuter, vérifier et documenter son lot indépendamment.

---

## 1. Chaîne des 5 Lots et Responsabilités Croisées

| Lot | Module principal | Responsable | Relecteur | Entrée | Sortie garantie |
|---|---|---|---|---|---|
| **Lot 1 — Données & Prétraitement** | `verifsig/lot1_pretraitement.py` (`pretraitement.py`, `donnees.py`) | Martha | Chloe | Dossier CEDAR (ou `--mock`) + `Config` | `SortieLot1` : `list[Echantillon]`, `SignaturePretraitee` (`bool[150, 220]`), `audit_biais_fond.json`, planches avant/après |
| **Lot 2 — Caractéristiques** | `verifsig/lot2_caracteristiques.py` (`caracteristiques.py`) | Chloe | David | `list[Echantillon]` + `Config` | `SortieLot2` : `representations` (`list[dict[str, float32[d]]]`) mis en cache disque SHA-1 (`data/processed/`), stats & figures |
| **Lot 3 — Décision** | `verifsig/lot3_decision.py` (`modeles.py`) | David | Prudencia | `representations`, `list[Essai]`, `familles`, `K` | `SortieLot3` : vecteurs de dissimilarité normalisés intra-signataire + scores continus (`distance`, `logistique`, `svm`) |
| **Lot 4 — Évaluation** | `verifsig/lot4_evaluation.py` (`protocole.py`, `evaluation.py`) | Prudencia | Patrick | `echantillons`, `representations`, `Config`, $K \in \{3, 5, 10\}$ | `SortieLot4` : 5 plis de 11/44 signataires, seuils calibrés sur train, `FAR`, `FRR`, `EER`, `AUC`, `comparaison.csv`, `ablation_familles.csv`, courbes ROC / FAR-FRR |
| **Lot 5 — Analyse des erreurs** | `verifsig/lot5_analyse.py` (`analyse.py`, `figures.py`) | Patrick | Martha | `Resultats` (Lot 4), `echantillons`, `representations` | `SortieLot5` : `erreurs_par_signataire.csv`, `statistiques_erreurs.json`, `correlations_erreur.csv`, `pires_erreurs.csv`, `fausses_acceptations.png`, `faux_rejets.png` |

---

## 2. Formats de Données Échangés

### Contrat 0 $\rightarrow$ Lot 1 : `Echantillon`
```python
@dataclass(frozen=True)
class Echantillon:
    chemin: Path         # Chemin vers le fichier image
    signataire: int      # Identifiant entier du signataire (1..55 sur CEDAR)
    numero: int          # Indice de l'échantillon (1..24 par classe sur CEDAR)
    authentique: bool    # True = authentique (original), False = imitation (forgeries)
```

### Contrat Lot 1 $\rightarrow$ Lot 2 : `SignaturePretraitee` & `AuditBiaisFond`
```python
@dataclass
class SignaturePretraitee:
    recadree: np.ndarray    # dtype=bool, shape=(H_encre, W_encre), True = encre, proportions préservées
    normalisee: np.ndarray  # dtype=bool, shape=(150, 220), True = encre, centrée avec marge=5 px
```
- **Invariant anti-biais de fond :** Le fond hors encre vaut strictement `False` (`0`). Deux scans identiques sur fonds gris différents (`240` vs `200`) produisent des matrices booléennes bit à bit identiques.

### Contrat Lot 2 $\rightarrow$ Lot 3 : `Representation` (`dict[str, np.ndarray]`)
Chaque élément `representations[i]` correspond exactement à `echantillons[i]` :
- `"geometrie"` : `float32[15]` — allongement $\ln(w/h)$, densité, centre de gravité, dispersion, solidité, excentricité, $\sin(2\theta)$, $\cos(2\theta)$, $\ln(1+N_{\text{comp}})$, 4 moments de Hu log-signés.
- `"profils"` : `float32[40]` — projections horizontale (20 bandes) et verticale (20 bandes), chacune de somme $1$.
- `"squelette"` : `float32[4]` — longueur relative, épaisseur relative, taux d'extrémités, taux d'intersections.
- `"hog"` : `float32[3456]` — orientations locales de gradients ($9$ bins, cellules $16\times 16$, blocs $2\times 2$).
- `"lbp"` : `float32[80]` — histogrammes LBP uniformes ($P=8, R=1$) au voisinage dilaté du tracé sur grille $2\times 4$.
- `"image"` : `bool[150, 220]` — image binaire normalisée conservée pour les planches d'analyse du Lot 5.

### Contrat Lot 3 $\rightarrow$ Lot 4 : `Essai` & Scores de Décision
```python
@dataclass(frozen=True)
class Essai:
    signataire: int          # Identifiant de la personne revendiquée
    tirage: int              # Numéro du tirage aléatoire des références (0..T-1)
    references: tuple[int, ...]  # K indices d'échantillons authentiques de `signataire`
    requete: int             # Indice de l'échantillon testé (JAMAIS dans `references`)
    type: str                # "authentique", "imitation", ou "aleatoire"
```
- **Score brut $\in \mathbb{R}$ :** convention croissante (plus élevé = plus probablement authentique).
- **Score recentré $s' = s - \tau_{\text{pli}}$ :** décision binaire $\text{Acceptée} \iff s' \ge 0$, où $\tau_{\text{pli}}$ est le seuil calibré uniquement sur le pli d'entraînement.

### Contrat Lot 4 $\rightarrow$ Lot 5 : `Resultats`
- `essais: list[Essai]` : ensemble complet des essais de test hors-échantillon (sur les 5 plis concaténés).
- `scores: float64[N_essais]` : scores recentrés ($s - \tau_{\text{pli}}$) produits pour chaque pli par un modèle et un seuil n'ayant jamais vu les signataires testés.
- `plis: list[dict]` : métriques détaillées pli par pli (`pli`, `signataires_entrainement`, `signataires_test`, `seuil`, `FAR`, `FRR`, `EER`, `AUC`).

---

## 3. Règles Précises du Protocole et Anti-Fuite (Non Négociables)

1. **Partition stricte en 5 plis de 11 signataires :**
   Les 55 signataires sont mélangés avec la graine fixe (`graine = 42`) et découpés en 5 groupes disjoints de 11 signataires. À chaque pli $p \in \{1..5\}$, $|\mathcal{S}_{\text{train}}^{(p)}| = 44$ et $|\mathcal{S}_{\text{test}}^{(p)}| = 11$, avec $\mathcal{S}_{\text{train}}^{(p)} \cap \mathcal{S}_{\text{test}}^{(p)} = \emptyset$.
2. **Tirage déterministe et exclusion stricte des $K$ références :**
   Pour chaque signataire $s$ et tirage $t$, le générateur `default_rng([graine, s, t])` sélectionne sans remise $K$ signatures authentiques ($K=5$ par défaut ; $K \in \{3, 5, 10\}$ en étude comparative). Les requêtes authentiques évaluées sont uniquement les $24 - K$ signatures restantes ($i \notin \text{references}$).
3. **Calibration du seuil $\tau_p$ exclusivement sur les 44 signataires d'entraînement :**
   Sur $\mathcal{S}_{\text{train}}^{(p)}$ (44 signataires), une validation croisée interne en 4 sous-plis de 11 signataires produit des scores hors-échantillon internes. Le seuil $\tau_p$ est le seuil d'égale erreur ($\mathrm{FAR}_{\text{interne}}(\tau_p) = \mathrm{FRR}_{\text{interne}}(\tau_p)$) obtenu par interpolation linéaire sur la courbe ROC interne. Le modèle final du pli $p$ est ensuite entraîné sur les 44 signataires et évalué sur les 11 signataires de $\mathcal{S}_{\text{test}}^{(p)}$ avec ce seuil $\tau_p$ figé d'avance.
4. **Imposteurs d'entraînement strictement internes au pli d'entraînement :**
   Lorsqu'on ajoute des signatures d'autres personnes (`ALEATOIRE`) pour régulariser la régression logistique et le SVM RBF, celles-ci proviennent exclusivement d'autres signataires appartenant à $\mathcal{S}_{\text{train}}^{(p)}$.
5. **Alerte automatique de vigilance (`EER < 1%`) :**
   Tout `EER < 0.01` déclenche un avertissement explicite dans les journaux, dans `mesures.json` et dans `sanity_checks.json` pour imposer le contrôle des plis, des références et du biais de fond.
