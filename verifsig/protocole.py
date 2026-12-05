"""Protocole expérimental anti-fuite : partition par signataire et tirage des références.

Règles non négociables appliquées et contrôlées :
  1. Séparation stricte par signataire : sur CEDAR (55 signataires), 5 plis disjoints
     de 11 signataires en test et 44 signataires en entraînement.
  2. Références jamais testées : les K signatures authentiques tirées avec graine fixe
     ne figurent jamais parmi les requêtes évaluées.
  3. Imposteurs aléatoires confinés au même sous-ensemble (train ou test) : aucune
     signature d'un signataire de test n'est vue pendant l'entraînement.
"""

from dataclasses import dataclass

import numpy as np

from .config import Config
from .donnees import SIGNATAIRES_CEDAR, Echantillon

AUTHENTIQUE = "authentique"
IMITATION = "imitation"      # imitation volontaire qualifiée (cas difficile)
ALEATOIRE = "aleatoire"      # signature authentique d'une autre personne du même groupe


@dataclass(frozen=True)
class Essai:
    signataire: int
    tirage: int
    references: tuple[int, ...]   # indices des K signatures authentiques de référence
    requete: int                  # indice de la signature soumise au système
    type: str

    @property
    def cible(self) -> int:
        return int(self.type == AUTHENTIQUE)


def plis_par_signataire(signataires, n_plis: int, graine: int) -> list[list[int]]:
    """Partitionne les signataires en `n_plis` groupes disjoints (5 x 11 sur CEDAR)."""
    uniques = np.array(sorted(set(signataires)))
    if len(uniques) < n_plis:
        raise ValueError(f"Il faut au moins {n_plis} signataires, {len(uniques)} trouvé(s).")
    np.random.default_rng(graine).shuffle(uniques)
    plis = [sorted(int(s) for s in pli) for pli in np.array_split(uniques, n_plis)]
    verifier_partition_plis(plis, uniques.tolist())
    return plis


def verifier_partition_plis(plis: list[list[int]], signataires_attendus: list[int] | None = None) -> None:
    """Garantit la disjonction stricte des plis et le format 5 x 11 lorsque N = 55."""
    tous = [s for pli in plis for s in pli]
    if len(tous) != len(set(tous)):
        raise AssertionError("Fuite détectée : un signataire apparaît dans plusieurs plis.")
    if signataires_attendus is not None and sorted(tous) != sorted(set(signataires_attendus)):
        raise AssertionError("Partition incomplète : des signataires manquent ou ont été ajoutés.")
    if len(set(tous)) == SIGNATAIRES_CEDAR and len(plis) == 5:
        tailles = [len(p) for p in plis]
        if tailles != [11, 11, 11, 11, 11]:
            raise AssertionError(f"Les 5 plis CEDAR doivent compter 11 signataires chacun, obtenu : {tailles}")


def verifier_absence_fuite_essais(echantillons: list[Echantillon],
                                  essais_train: list[Essai],
                                  essais_test: list[Essai],
                                  signataires_train: list[int],
                                  signataires_test: list[int]) -> None:
    """Vérifie dynamiquement les règles anti-fuite 1 et 2 sur un pli."""
    ens_train = set(signataires_train)
    ens_test = set(signataires_test)
    if not ens_train.isdisjoint(ens_test):
        raise AssertionError(f"Fuite signataires train/test : intersection {ens_train & ens_test}")

    for nom_lot, essais, autorises in (
        ("entrainement", essais_train, ens_train),
        ("test", essais_test, ens_test),
    ):
        for e in essais:
            if e.signataire not in autorises:
                raise AssertionError(f"Signataire {e.signataire} hors groupe autorisé ({nom_lot}).")
            if e.requete in e.references:
                raise AssertionError(
                    f"Fuite référence/requête : l'indice {e.requete} est dans les références ({nom_lot})."
                )
            if len(set(e.references)) != len(e.references):
                raise AssertionError(f"Références dupliquées dans un essai ({nom_lot}).")
            for r in e.references:
                ech = echantillons[r]
                if not ech.authentique or ech.signataire != e.signataire:
                    raise AssertionError(f"Référence invalide {r} pour le signataire {e.signataire}.")
            ech_req = echantillons[e.requete]
            if ech_req.signataire not in autorises:
                raise AssertionError(
                    f"Fuite inter-signataires ({nom_lot}) : requête issue du signataire {ech_req.signataire}."
                )


def essais_entrainement(echantillons: list[Echantillon], signataires, config: Config) -> list[Essai]:
    """Essais d'apprentissage : authentiques hors-références, imitations et imposteurs aléatoires."""
    return construire_essais(
        echantillons, signataires, config,
        avec_aleatoires=True, max_aleatoires=config.n_aleatoires_entrainement,
    )


def construire_essais(echantillons: list[Echantillon], signataires, config: Config,
                      avec_aleatoires: bool = False,
                      max_aleatoires: int | None = None) -> list[Essai]:
    """Construit de manière déterministe tous les essais des signataires fournis."""
    signataires = sorted(set(signataires))
    authentiques = {s: [] for s in signataires}
    imitations = {s: [] for s in signataires}
    for i, e in enumerate(echantillons):
        if e.signataire in authentiques:
            (authentiques if e.authentique else imitations)[e.signataire].append(i)

    essais: list[Essai] = []
    for s in signataires:
        if len(authentiques[s]) <= config.n_references:
            raise ValueError(
                f"Signataire {s} : {len(authentiques[s])} signatures authentiques disponibles, "
                f"il en faut strictement plus que K={config.n_references}."
            )
        for t in range(config.n_tirages):
            rng = np.random.default_rng([config.graine, s, t])
            refs = tuple(sorted(
                int(i) for i in rng.choice(authentiques[s], config.n_references, replace=False)
            ))
            essais += [Essai(s, t, refs, i, AUTHENTIQUE) for i in authentiques[s] if i not in refs]
            essais += [Essai(s, t, refs, i, IMITATION) for i in imitations[s]]
            if avec_aleatoires:
                autres = [a for a in signataires if a != s]
                if max_aleatoires is not None and max_aleatoires < len(autres):
                    autres = sorted(int(a) for a in rng.choice(autres, max_aleatoires, replace=False))
                essais += [
                    Essai(s, t, refs, int(rng.choice(authentiques[autre])), ALEATOIRE)
                    for autre in autres
                ]
    return essais
