"""Tests unitaires et d'intégration des 5 lots, des contrats inter-lots et des garde-fous anti-fuite."""

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from verifsig.config import FAMILLES_FORME, Config
from verifsig.contrats import executer_controle_inter_lots
from verifsig.donnees import detecter_dossier_cedar, ecrire_image, indexer
from verifsig.evaluation import Resultats
from verifsig.lot1_pretraitement import executer_lot1
from verifsig.lot2_caracteristiques import executer_lot2
from verifsig.lot3_decision import executer_lot3
from verifsig.lot4_evaluation import executer_lot4
from verifsig.lot5_analyse import executer_lot5
from verifsig.pretraitement import auditer_biais_fond
from verifsig.protocole import (
    AUTHENTIQUE,
    IMITATION,
    Essai,
    plis_par_signataire,
    verifier_absence_fuite_essais,
)
from verifsig.synthetique import generer


def _image_signature_simple(fond: int, decaler_x: int = 0) -> np.ndarray:
    img = np.full((180, 360), fond, dtype=np.uint8)
    pts = np.array([[40 + decaler_x, 120], [110, 65], [190, 130], [280, 75], [320, 115]], dtype=np.int32)
    cv2.polylines(img, [pts], False, 35, 3, cv2.LINE_AA)
    return img


class TestDetectionSoupleEtBiaisFond(unittest.TestCase):
    def test_detection_noms_et_dossiers_varies(self):
        with tempfile.TemporaryDirectory() as tmp:
            racine = Path(tmp)
            ecrire_image(racine / "originals" / "org_01_01.png", _image_signature_simple(240))
            ecrire_image(racine / "full_org" / "2_1.png", _image_signature_simple(240))
            ecrire_image(racine / "forgeries" / "forg_01_01.tif", _image_signature_simple(240, 5))
            ecrire_image(racine / "full_forg" / "2_1.bmp", _image_signature_simple(240, 5))
            # Doublon volontaire dans un sous-dossier miroir
            ecrire_image(racine / "copie" / "original_1_1.png", _image_signature_simple(240))

            echs = indexer(racine)
            self.assertEqual(len(echs), 4)
            self.assertEqual(sorted({e.signataire for e in echs}), [1, 2])

    def test_message_clair_si_cedar_absent(self):
        with tempfile.TemporaryDirectory() as tmp:
            inexistant = Path(tmp) / "dossier_absent"
            with self.assertRaises(FileNotFoundError) as ctx:
                detecter_dossier_cedar(inexistant)
            self.assertIn("--mock", str(ctx.exception))

    def test_biais_fond_detecte_en_brut_et_neutralise_apres_lot1(self):
        with tempfile.TemporaryDirectory() as tmp:
            racine = Path(tmp)
            for i in range(1, 7):
                # Authentiques sur fond très clair (245), imitations sur fond grisé (205)
                ecrire_image(racine / f"original_1_{i}.png", _image_signature_simple(245, i))
                ecrire_image(racine / f"forgeries_1_{i}.png", _image_signature_simple(205, i))
            echs = indexer(racine)
            audit = auditer_biais_fond(echs)
            self.assertTrue(audit["biais_fond_brut_detecte"])
            self.assertEqual(audit["bruit_marge_apres_lot1"], 0.0)
            self.assertTrue(audit["biais_fond_neutralise_apres_lot1"])


class TestReglesProtocolairesEtAlerte(unittest.TestCase):
    def test_partition_55_signataires_en_5_plis_de_11(self):
        plis = plis_par_signataire(range(1, 56), n_plis=5, graine=42)
        self.assertEqual([len(p) for p in plis], [11, 11, 11, 11, 11])
        for p in plis:
            train = [s for s in range(1, 56) if s not in p]
            self.assertEqual(len(train), 44)
            self.assertTrue(set(train).isdisjoint(p))

    def test_garde_fou_detecte_fuite_reference_dans_requete(self):
        with tempfile.TemporaryDirectory() as tmp:
            dossier = generer(tmp, n_signataires=4, n_par_classe=4, graine=1)
            echs = indexer(dossier)
            # Essai frauduleux où la requête 0 figure aussi dans les références (0, 1)
            essai_fuite = [Essai(signataire=1, tirage=0, references=(0, 1), requete=0, type=AUTHENTIQUE)]
            with self.assertRaises(AssertionError):
                verifier_absence_fuite_essais(echs, essai_fuite, [], [1, 2], [3, 4])

    def test_alerte_eer_quasi_nul(self):
        essais = [
            Essai(1, 0, (0, 1), 2, AUTHENTIQUE),
            Essai(1, 0, (0, 1), 3, AUTHENTIQUE),
            Essai(1, 0, (0, 1), 4, IMITATION),
            Essai(1, 0, (0, 1), 5, IMITATION),
        ]
        scores = np.array([2.5, 1.8, -1.9, -2.4])
        plis = [{"pli": 1, "FAR": 0.0, "FRR": 0.0, "EER": 0.0, "AUC": 1.0}]
        res = Resultats("svm", essais, scores, plis, seuil_alerte_eer=0.01)
        mes = res.mesures()
        self.assertTrue(mes["alerte_eer_quasi_nul"])
        self.assertIn("ALERTE VIGILANCE", mes["message_alerte"])


class TestContratsCinqLotsBoutEnBout(unittest.TestCase):
    def test_chaine_5_lots_et_sanity_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            racine = Path(tmp)
            dossier_data = generer(racine / "mock_data", n_signataires=6, n_par_classe=6, graine=7)
            dossier_out = racine / "outputs"
            cfg = Config(
                familles=FAMILLES_FORME,
                n_references=3,
                n_plis=3,
                n_plis_internes=2,
                n_tirages=1,
                graine=42,
            )

            s1 = executer_lot1(dossier_data, config=cfg, dossier_sortie=dossier_out)
            s2 = executer_lot2(s1.echantillons, config=cfg, cache=False, n_jobs=1, dossier_sortie=dossier_out)
            s3 = executer_lot3(s1.echantillons, s2.representations, config=cfg, dossier_sortie=dossier_out)
            self.assertEqual(s3.dimension_comparaison, 14)  # 4 * 3 familles + 2 z-scores

            s4 = executer_lot4(
                s1.echantillons, s2.representations, config=cfg,
                valeurs_k=(3,), avec_ablation=False, dossier_sortie=dossier_out,
                journal=lambda _: None,
            )
            s5 = executer_lot5(
                s4.resultats_reference[s4.meilleur_modele],
                s1.echantillons, s2.representations, dossier_sortie=dossier_out,
            )
            rapport = executer_controle_inter_lots(
                s1, s2, s3, s4, s5, config=cfg, dossier_sortie=dossier_out
            )
            self.assertTrue(rapport.tous_valides)
            self.assertTrue((dossier_out / "sanity_checks_inter_lots.md").is_file())


if __name__ == "__main__":
    unittest.main()
