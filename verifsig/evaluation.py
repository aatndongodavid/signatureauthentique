"""Lot 4 (bas niveau) — Validation croisée 5 plis par signataire et métriques biométriques.

Métriques :
  - FAR : proportion d'imitations acceptées au seuil calibré sur l'entraînement.
  - FRR : proportion de signatures authentiques rejetées au seuil calibré sur l'entraînement.
  - EER : taux d'égale erreur (interpolation linéaire au point FAR = FRR).
  - AUC : aire sous la courbe ROC.

Vigilance : si EER < `config.seuil_alerte_eer` (1 % par défaut), émission d'un
avertissement explicite (vérification de fuite de données, références ou biais de fond).
"""

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from .config import Config
from .modeles import creer_modele
from .protocole import (
    ALEATOIRE,
    IMITATION,
    construire_essais,
    essais_entrainement,
    plis_par_signataire,
    verifier_absence_fuite_essais,
)


def far_frr(cibles, scores, seuil: float) -> tuple[float, float]:
    cibles = np.asarray(cibles, dtype=bool)
    accepte = np.asarray(scores) >= seuil
    far = float(accepte[~cibles].mean()) if (~cibles).any() else float("nan")
    frr = float((~accepte[cibles]).mean()) if cibles.any() else float("nan")
    return far, frr


def eer(cibles, scores) -> tuple[float, float]:
    """Renvoie (EER, seuil) par interpolation linéaire sur la courbe ROC."""
    fpr, tpr, seuils = roc_curve(cibles, scores, drop_intermediate=False)
    ecart = fpr - (1.0 - tpr)
    i = int(np.argmax(ecart >= 0))
    j = max(i - 1, 0)
    poids = 0.0 if ecart[i] == ecart[j] else -ecart[j] / (ecart[i] - ecart[j])
    taux = fpr[j] + poids * (fpr[i] - fpr[j])
    if not np.isfinite(seuils[j]):
        seuil = seuils[i]
    else:
        seuil = seuils[j] + poids * (seuils[i] - seuils[j])
    return float(taux), float(seuil)


@dataclass
class Resultats:
    modele: str
    essais: list
    scores: np.ndarray
    plis: list
    seuil_alerte_eer: float = 0.01

    def masque(self, negatifs: str = IMITATION) -> np.ndarray:
        """Sélectionne les essais authentiques + un type d'imposteurs (imitations ou aléatoires)."""
        autre = ALEATOIRE if negatifs == IMITATION else IMITATION
        return np.array([e.type != autre for e in self.essais])

    def cibles(self) -> np.ndarray:
        return np.array([e.cible for e in self.essais])

    def mesures(self) -> dict:
        m = self.masque()
        c, s = self.cibles()[m], self.scores[m]
        far, frr = far_frr(c, s, 0.0)
        taux_eer, _ = eer(c, s)
        alerte = bool(taux_eer < self.seuil_alerte_eer)
        message_alerte = (
            f"ALERTE VIGILANCE : EER anormalement proche de 0 % ({taux_eer:.2%}). "
            "Vérifier l'absence de fuite de données entre plis, l'exclusion des K références "
            "et l'absence de biais de fond entre authentiques et imitations."
            if alerte else None
        )
        resultat = {
            "modele": self.modele,
            "FAR": far,
            "FRR": frr,
            "exactitude_equilibree": 1.0 - (far + frr) / 2.0,
            "EER": taux_eer,
            "AUC": float(roc_auc_score(c, s)),
            "FAR_moyen_plis": float(np.mean([p["FAR"] for p in self.plis])),
            "FAR_ecart_type_plis": float(np.std([p["FAR"] for p in self.plis])),
            "FRR_moyen_plis": float(np.mean([p["FRR"] for p in self.plis])),
            "FRR_ecart_type_plis": float(np.std([p["FRR"] for p in self.plis])),
            "EER_moyen_plis": float(np.mean([p["EER"] for p in self.plis])),
            "EER_ecart_type_plis": float(np.std([p["EER"] for p in self.plis])),
            "AUC_moyen_plis": float(np.mean([p["AUC"] for p in self.plis])),
            "AUC_ecart_type_plis": float(np.std([p["AUC"] for p in self.plis])),
            "alerte_eer_quasi_nul": alerte,
        }
        if message_alerte is not None:
            resultat["message_alerte"] = message_alerte
        types = np.array([e.type for e in self.essais])
        if (types == ALEATOIRE).any():
            resultat["FAR_aleatoires"] = float((self.scores[types == ALEATOIRE] >= 0).mean())
        return resultat


def choisir_seuil(nom: str, echantillons, representations, signataires,
                  config: Config, options: dict | None = None) -> float:
    """Détermine le seuil EER par validation croisée interne sur les SEULS signataires
    d'entraînement (44 signataires en 4 sous-plis de 11 sur CEDAR)."""
    options = options or {}
    n_plis = min(config.n_plis_internes, len(signataires))
    cibles, scores = [], []
    for validation in plis_par_signataire(signataires, n_plis, config.graine + 1):
        app = [s for s in signataires if s not in validation]
        modele = creer_modele(nom, config.graine, familles=config.familles, **options)
        modele.entrainer(representations, essais_entrainement(echantillons, app, config))
        essais_val = construire_essais(echantillons, validation, config)
        scores.append(modele.scores(representations, essais_val))
        cibles.append([e.cible for e in essais_val])
    return eer(np.concatenate(cibles), np.concatenate(scores))[1]


def validation_croisee(nom: str, echantillons, representations, config: Config = Config(),
                       options: dict | None = None, journal=print) -> Resultats:
    """Validation croisée externe par signataire (5 plis de 11 test / 44 train sur CEDAR)."""
    options = options or {}
    signataires = sorted({e.signataire for e in echantillons})
    plis = plis_par_signataire(signataires, config.n_plis, config.graine)
    tous_essais, tous_scores, lignes = [], [], []

    for n, test in enumerate(plis, 1):
        app = [s for s in signataires if s not in test]
        seuil = choisir_seuil(nom, echantillons, representations, app, config, options)

        essais_tr = essais_entrainement(echantillons, app, config)
        essais_te = construire_essais(echantillons, test, config, avec_aleatoires=True)
        verifier_absence_fuite_essais(echantillons, essais_tr, essais_te, app, test)

        modele = creer_modele(nom, config.graine, familles=config.familles, **options)
        modele.entrainer(representations, essais_tr)
        scores = modele.scores(representations, essais_te) - seuil

        m = np.array([e.type != ALEATOIRE for e in essais_te])
        cibles = np.array([e.cible for e in essais_te])[m]
        far, frr = far_frr(cibles, scores[m], 0.0)
        taux_eer, _ = eer(cibles, scores[m])
        auc_pli = float(roc_auc_score(cibles, scores[m]))

        lignes.append({
            "pli": n,
            "signataires_entrainement": len(app),
            "signataires_test": len(test),
            "ids_test": " ".join(str(s) for s in test),
            "seuil": seuil,
            "FAR": far,
            "FRR": frr,
            "EER": taux_eer,
            "AUC": auc_pli,
        })
        journal(
            f"  pli {n}/{len(plis)} ({len(app)} train / {len(test)} test) : "
            f"FAR {far:6.2%}  FRR {frr:6.2%}  EER {taux_eer:6.2%}  AUC {auc_pli:.4f}"
        )
        tous_essais += essais_te
        tous_scores.append(scores)

    resultats = Resultats(
        modele=nom,
        essais=tous_essais,
        scores=np.concatenate(tous_scores),
        plis=lignes,
        seuil_alerte_eer=config.seuil_alerte_eer,
    )
    bilan = resultats.mesures()
    if bilan["alerte_eer_quasi_nul"]:
        journal(f"  [!] {bilan['message_alerte']}")
    return resultats
