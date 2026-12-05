"""Lecture et détection souple du jeu de données CEDAR (55 signataires, 24+24 images).

Reconnaît automatiquement les structures de dossiers et conventions de nommage
courantes de l'archive publique CEDAR :
  - Standard : `original_<signataire>_<numéro>.png`, `forgeries_<signataire>_<numéro>.png`
  - Variantes : `org_`, `genuine_`, `forg_`, `forgery_`, numéros avec zéros (`01_01`)
  - Sous-dossiers par classe (`full_org/1_1.png`, `full_forg/1_1.png`, `originals/`, `forgeries/`)
"""

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import DOSSIER_CEDAR, DOSSIERS_CANDIDATS_CEDAR

EXTENSIONS_IMAGES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".pgm"}

MOTIF_EXPLICITE = re.compile(
    r"^(original|originals|org|genuine|forgeries|forgery|forg)[_-](\d+)[_-](\d+)$",
    re.IGNORECASE,
)
MOTIF_COUPLE = re.compile(r"^(\d+)[_-](\d+)$")

PREFIXES_AUTHENTIQUES = {"original", "originals", "org", "genuine"}
DOSSIERS_AUTHENTIQUES = {"full_org", "org", "original", "originals", "genuine", "authentic"}
DOSSIERS_IMITATIONS = {"full_forg", "forg", "forgery", "forgeries", "skilled_forgeries"}

SIGNATAIRES_CEDAR = 55
PAR_CLASSE_CEDAR = 24
FICHIER_MARQUEUR_MOCK = "MOCK_DATASET.json"


@dataclass(frozen=True)
class Echantillon:
    chemin: Path
    signataire: int
    numero: int
    authentique: bool


def _interpreter_chemin(chemin: Path) -> tuple[int, int, bool] | None:
    """Extrait (signataire, numero, authentique) depuis le nom du fichier ou ses dossiers parents."""
    if chemin.suffix.lower() not in EXTENSIONS_IMAGES:
        return None
    stem = chemin.stem

    m = MOTIF_EXPLICITE.match(stem)
    if m:
        authentique = m.group(1).lower() in PREFIXES_AUTHENTIQUES
        return int(m.group(2)), int(m.group(3)), authentique

    m2 = MOTIF_COUPLE.match(stem)
    if m2:
        parents = {p.lower() for p in chemin.parts[:-1]}
        if parents & DOSSIERS_AUTHENTIQUES:
            return int(m2.group(1)), int(m2.group(2)), True
        if parents & DOSSIERS_IMITATIONS:
            return int(m2.group(1)), int(m2.group(2)), False
    return None


def detecter_dossier_cedar(dossier: Path | str | None = None) -> Path:
    """Recherche souple d'un dossier contenant CEDAR et message explicite en cas d'absence."""
    if dossier is not None:
        cible = Path(dossier)
        if cible.is_dir():
            return cible
        # Si l'utilisateur a laissé le défaut mais placé CEDAR dans un autre dossier candidat
        if cible.resolve() != DOSSIER_CEDAR.resolve():
            raise FileNotFoundError(
                f"Dossier de données introuvable : {cible}\n"
                "Vérifiez le chemin passé à `--data` ou utilisez `--mock` pour un test synthétique rapide."
            )

    for candidat in DOSSIERS_CANDIDATS_CEDAR:
        if candidat.is_dir():
            for f in candidat.rglob("*"):
                if f.is_file() and _interpreter_chemin(f) is not None:
                    return candidat

    chemins_testes = "\n  - ".join(str(p) for p in DOSSIERS_CANDIDATS_CEDAR)
    raise FileNotFoundError(
        "Jeu de données CEDAR introuvable dans les emplacements habituels :\n"
        f"  - {chemins_testes}\n\n"
        "Actions possibles :\n"
        "  1. Extraire l'archive CEDAR dans `data/raw/CEDAR/` (ex. `full_org/original_1_1.png`, `full_forg/forgeries_1_1.png`),\n"
        "  2. Indiquer votre dossier existant via `--data CHEMIN/VERS/CEDAR`,\n"
        "  3. Tester immédiatement toute la chaîne de bout en bout avec `--mock` :\n"
        "     python run_pipeline.py --mock"
    )


def est_jeu_mock(dossier: Path | str) -> bool:
    """Indique si le dossier correspond à un jeu synthétique généré en mode `--mock`."""
    d = Path(dossier)
    return (d / FICHIER_MARQUEUR_MOCK).is_file() or "mock" in d.name.lower() or "synthetique" in d.name.lower()


def indexer(dossier: Path | str | None = None) -> list[Echantillon]:
    """Liste toutes les signatures trouvées sous `dossier`, triées et sans doublon."""
    if dossier is None:
        dossier = detecter_dossier_cedar(None)
    else:
        dossier = Path(dossier)
        if not dossier.is_dir():
            dossier = detecter_dossier_cedar(dossier)

    trouves: dict[tuple[int, bool, int], Echantillon] = {}
    for chemin in sorted(dossier.rglob("*")):
        if not chemin.is_file():
            continue
        infos = _interpreter_chemin(chemin)
        if infos is None:
            continue
        signataire, numero, authentique = infos
        cle = (signataire, not authentique, numero)
        # Certaines archives CEDAR contiennent un sous-dossier dupliqué : on garde la 1re copie.
        trouves.setdefault(cle, Echantillon(chemin, signataire, numero, authentique))

    if not trouves:
        raise FileNotFoundError(
            f"Aucune signature reconnue (`original_<id>_<n>` / `forgeries_<id>_<n>`) sous {dossier}.\n"
            "Formats acceptés : PNG/JPG/TIF/BMP nommés `original_1_1.png` et `forgeries_1_1.png`, "
            "ou rangés dans `full_org/` et `full_forg/`. Utilisez `--mock` pour tester sans CEDAR."
        )
    return [trouves[c] for c in sorted(trouves)]


def resumer(echantillons: list[Echantillon], dossier: Path | str | None = None) -> dict:
    """Compte les signatures par signataire et vérifie la conformité CEDAR (55 x 24 + 24)."""
    authentiques = Counter(e.signataire for e in echantillons if e.authentique)
    imitations = Counter(e.signataire for e in echantillons if not e.authentique)
    signataires = sorted(set(authentiques) | set(imitations))
    incomplets = [
        s for s in signataires
        if authentiques[s] != PAR_CLASSE_CEDAR or imitations[s] != PAR_CLASSE_CEDAR
    ]
    mock = est_jeu_mock(dossier) if dossier is not None else any(
        est_jeu_mock(e.chemin.parent.parent) for e in echantillons[:1]
    )
    infos_mock = None
    if dossier is not None and (Path(dossier) / FICHIER_MARQUEUR_MOCK).is_file():
        infos_mock = json.loads((Path(dossier) / FICHIER_MARQUEUR_MOCK).read_text(encoding="utf-8"))

    return {
        "signataires": len(signataires),
        "ids_signataires": signataires,
        "authentiques": sum(authentiques.values()),
        "imitations": sum(imitations.values()),
        "total_images": len(echantillons),
        "incomplets": incomplets,
        "complet": len(signataires) == SIGNATAIRES_CEDAR and not incomplets and not mock,
        "format_55x24": len(signataires) == SIGNATAIRES_CEDAR and not incomplets,
        "est_mock": mock,
        "infos_mock": infos_mock,
    }


def lire_image(chemin: Path | str) -> np.ndarray:
    """Lit une image en niveaux de gris uint8 (compatible chemins Windows accentués)."""
    octets = np.fromfile(str(chemin), dtype=np.uint8)
    image = cv2.imdecode(octets, cv2.IMREAD_GRAYSCALE) if octets.size else None
    if image is None:
        raise ValueError(f"Image illisible : {chemin}")
    return image


def ecrire_image(chemin: Path | str, image: np.ndarray) -> None:
    """Écrit une image sur disque (compatible chemins Windows accentués)."""
    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    ok, tampon = cv2.imencode(chemin.suffix, image)
    if not ok:
        raise ValueError(f"Écriture impossible : {chemin}")
    tampon.tofile(str(chemin))
