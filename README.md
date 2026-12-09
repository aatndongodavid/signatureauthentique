# Vérification de signatures manuscrites hors ligne sur CEDAR (Thème 5 — Groupe G5)

À partir de $K$ signatures authentiques de référence d'un signataire ($K=5$ par défaut, comparé à $K=3$ et $K=10$), le système décide si une signature soumise est **authentique** ou une **imitation**.

## Installation

```powershell
pip install -r requirements.txt
```

## Données (Détection Souple de CEDAR & Mode `--mock`)

- **Avec CEDAR (2 640 images : 55 signataires × 24 authentiques + 24 imitations) :**
  Extraire l'archive publique CEDAR dans `data/raw/CEDAR/` (ou `data/CEDAR/`, `data/signatures/`). Le chargeur détecte automatiquement les sous-dossiers (`full_org/`, `full_forg/`, `originals/`, `forgeries/`) et les conventions de nommage courantes (`original_1_1.png`, `forgeries_1_1.png`, `org_01_01.png`, `forg_1_1.tif`, etc.).
- **Sans CEDAR (validation immédiate de bout en bout) :**
  Utiliser l'option `--mock` qui génère de façon déterministe 55 signataires synthétiques afin d'exécuter et contrôler l'intégralité des **Lots 1 à 5** et les 5 plis de 11 signataires. *(Les chiffres obtenus en `--mock` n'ont aucune valeur scientifique et ne doivent pas figurer au rapport).*

## Exécution Reproductible (Pipeline Complet Lots 1 à 5)

```powershell
# 1. Tester immédiatement tout le pipeline (Lots 1 à 5 + sanity checks) en mode factice rapide :
python run_pipeline.py --mock

# 2. Exécuter la campagne scientifique complète sur CEDAR (détection automatique) :
python run_pipeline.py

# 3. Spécifier explicitement l'emplacement de CEDAR ou alléger les tirages :
python run_pipeline.py --data chemin/vers/CEDAR
```

Commandes unitaires complémentaires (`main.py`) :
```powershell
python main.py donnees --mock
python main.py evaluer --mock --modele svm --references 5
python main.py comparer --mock --modeles distance logistique svm --references 3 5 10
python main.py verifier --systeme outputs/CEDAR_mock/modele_final/verificateur_svm_5ref.joblib --references a.png b.png c.png --requete q.png --figure verdict.png
```

Tests unitaires, anti-fuite et contrats inter-lots :
```powershell
python -m unittest discover -s tests -t . -v
```

## Architecture Découpée en 5 Lots & Relecture Croisée

Les schémas d'échange explicites entre lots sont documentés dans [docs/contrats_lots.md](docs/contrats_lots.md).

| Lot | Modules | Rôle | Livrables générés dans `outputs/<campagne>/` |
|---|---|---|---|
| **Lot 1 — Prétraitement** | `verifsig/lot1_pretraitement.py`, `pretraitement.py`, `donnees.py` | Gris, médian $3\times3$, Otsu, nettoyage $<20\text{ px}$, recadrage, normalisation $150\times220$, audit biais de fond | `lot1_pretraitement/bilan_donnees.json`, `audit_biais_fond.json`, `controle_biais_fond.png`, `etapes_*.png` |
| **Lot 2 — Caractéristiques** | `verifsig/lot2_caracteristiques.py`, `caracteristiques.py` | Forme géométrique (15), profils (40), squelette (4), HOG (3456), LBP (80) + cache disque SHA-1 | `lot2_caracteristiques/familles_caracteristiques.csv`, `contrat_lot2.json`, `illustration_descripteurs_*.png` |
| **Lot 3 — Décision** | `verifsig/lot3_decision.py`, `modeles.py` | Dissimilarités relatives intra-signataire, baseline `distance`, `logistique`, `svm` (RBF) | `lot3_decision/contrat_lot3.json`, `poids_logistique_pli1.csv` |
| **Lot 4 — Évaluation** | `verifsig/lot4_evaluation.py`, `protocole.py`, `evaluation.py` | Validation croisée 5 plis (11 test / 44 train), seuil calibré sur train, FAR, FRR, EER, ROC+AUC, $K \in \{3,5,10\}$, ablations | `lot4_evaluation/comparaison_modeles_k.csv`, `ablation_familles.csv`, `roc_comparaison_*ref.png`, `effet_k_references.png` |
| **Lot 5 — Analyse d'erreurs** | `verifsig/lot5_analyse.py`, `analyse.py`, `figures.py` | Signataires difficiles, corrélations de Spearman, planches fausses acceptations / faux rejets | `lot5_analyse_erreurs/erreurs_par_signataire.csv`, `statistiques_erreurs.json`, `fausses_acceptations.png`, `faux_rejets.png` |
| **Contrôle croisé** | `verifsig/contrats.py` | Vérification automatique des contrats d'échange et règles anti-fuite entre les 5 lots | `sanity_checks_inter_lots.json`, `sanity_checks_inter_lots.md` |

## Règles Protocolaires Non Négociables

1. **Séparation stricte en 5 plis de 11 signataires :** 44 signataires à l'entraînement, 11 au test ; chaque signataire est testé une seule fois.
2. **Références jamais testées :** les $K$ signatures authentiques de référence (tirées avec graine fixe) sont exclues des requêtes évaluées.
3. **Seuil calibré exclusivement sur l'entraînement :** estimé par validation croisée interne (4 sous-plis) sur les 44 signataires d'entraînement uniquement.
4. **Sobriété et reproductibilité :** graine fixe (`42`), cache disque automatique (`data/processed/`), pas de réseau siamois dans le cœur du pipeline (réservé aux perspectives), données et caches exclus par `.gitignore`.
5. **Vigilance sur scores quasi parfaits :** tout `EER < 1 %` déclenche une alerte explicite invitant à contrôler l'absence de fuite, les références et le biais de fond.

## Interface de test (SignGuard)

Interface web qui compare une signature à vérifier avec 3 à 5 signatures de référence, avec les trois modèles (distance, régression logistique, SVM) entraînés sur CEDAR.

### Lancement

À la racine du projet :

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

L'interface s'ouvre sur http://localhost:8501. Pour l'arrêter, faire Ctrl+C dans le terminal.

### Fichiers utilisés

- `app.py` : l'interface.
- `.streamlit/config.toml` : le thème (fond blanc, rose et violet).
- `outputs/modeles/` : `CEDAR_distance.joblib`, `CEDAR_logistique.joblib`, `CEDAR_svm.joblib`.
- `diapos/` : les diapositives de la présentation, en PNG.

### Utilisation

1. Onglet « Tester une signature » : choisir le modèle.
2. Déposer 3 à 5 signatures de référence authentiques (5 recommandées).
3. Déposer la signature à vérifier, puis cliquer sur « Soumettre ».

### Si les modèles sont absents

Les fichiers `.joblib` sont ajoutés de force au dépôt, car `outputs/` est dans `.gitignore`. Pour les régénérer sur CEDAR :

```powershell
python main.py entrainer --data "CHEMIN_CEDAR" --modele distance --sortie outputs\modeles\CEDAR_distance.joblib
python main.py entrainer --data "CHEMIN_CEDAR" --modele logistique --sortie outputs\modeles\CEDAR_logistique.joblib
python main.py entrainer --data "CHEMIN_CEDAR" --modele svm --sortie outputs\modeles\CEDAR_svm.joblib
```