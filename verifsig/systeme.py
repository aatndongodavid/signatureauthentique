"""Système final autonome : K références authentiques + 1 requête -> Décision."""

from dataclasses import dataclass
from pathlib import Path

import joblib

from .caracteristiques import VERSION, decrire, extraire
from .config import Config
from .donnees import lire_image
from .evaluation import choisir_seuil
from .modeles import creer_modele
from .protocole import AUTHENTIQUE, Essai, essais_entrainement


@dataclass
class Decision:
    authentique: bool
    score: float  # écart signé au seuil calibré : >= 0 signifie acceptée

    def __str__(self) -> str:
        verdict = "AUTHENTIQUE" if self.authentique else "IMITATION PROBABLE"
        return f"{verdict} (score {self.score:+.3f}, seuil 0)"


class Verificateur:
    def __init__(self, modele, seuil: float, config: Config):
        self.modele = modele
        self.seuil = seuil
        self.config = config

    @classmethod
    def entrainer(cls, echantillons, nom: str = "svm", config: Config = Config(),
                  options: dict | None = None) -> "Verificateur":
        """Entraîne le modèle sur l'ensemble des signataires fournis et calibre son seuil."""
        options = options or {}
        representations = extraire(echantillons, config)
        signataires = sorted({e.signataire for e in echantillons})
        seuil = choisir_seuil(nom, echantillons, representations, signataires, config, options)
        modele = creer_modele(nom, config.graine, familles=config.familles, **options)
        modele.entrainer(representations, essais_entrainement(echantillons, signataires, config))
        return cls(modele, seuil, config)

    def verifier(self, references, requete) -> Decision:
        """Compare une signature `requete` à une liste d'au moins 2 `references` authentiques."""
        if len(references) < 2:
            raise ValueError("Fournissez au moins deux signatures de référence.")
        representations = [decrire(lire_image(p), self.config) for p in [*references, requete]]
        n = len(references)
        essai = Essai(0, 0, tuple(range(n)), n, AUTHENTIQUE)
        score = float(self.modele.scores(representations, [essai])[0]) - self.seuil
        return Decision(score >= 0.0, score)

    def sauvegarder(self, chemin: Path | str) -> None:
        chemin = Path(chemin)
        chemin.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"version": VERSION, "systeme": self}, chemin)

    @classmethod
    def charger(cls, chemin: Path | str) -> "Verificateur":
        contenu = joblib.load(chemin)
        if contenu["version"] != VERSION:
            raise ValueError("Modèle créé avec une ancienne version des caractéristiques : réentraînez-le.")
        return contenu["systeme"]
