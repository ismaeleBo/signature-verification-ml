"""Controlli della Fase 5 che non richiedono le immagini CEDAR: girano sulla CPU."""
import unittest

import numpy as np
import torch

from src import dataset as ds
from src.model_cnn import ReteDueRami
from src.pairs import all_training_pairs
from src.train import aumenta


class TestReteDueRami(unittest.TestCase):
    def test_simmetrica_per_costruzione(self):
        a = (torch.rand(6, 1, 48, 96, generator=torch.Generator().manual_seed(1)) > 0.9).float()
        b = (torch.rand(6, 1, 48, 96, generator=torch.Generator().manual_seed(2)) > 0.9).float()
        for bn in (False, True):
            torch.manual_seed(0)
            rete = ReteDueRami(bn).eval()
            with torch.no_grad():
                self.assertTrue(torch.allclose(rete(a, b), rete(b, a), atol=1e-6), bn)

    def test_simmetrica_anche_in_addestramento_con_batchnorm(self):
        # le statistiche del batch si stimano sulle 2B immagini insieme:
        # scambiare a e b non le cambia. Il dropout si spegne per confrontare.
        torch.manual_seed(0)
        rete = ReteDueRami(True).train()
        rete.testa[2].p = 0.0
        a = (torch.rand(6, 1, 48, 96) > 0.9).float()
        b = (torch.rand(6, 1, 48, 96) > 0.9).float()
        with torch.no_grad():
            self.assertTrue(torch.allclose(rete(a, b), rete(b, a), atol=1e-5))

    def test_coppia_identica_e_ramo_unico(self):
        x = (torch.rand(3, 1, 48, 96) > 0.9).float()
        # un solo ramo: i parametri esistono una volta sola. Senza BatchNorm
        # 3 pesi e 3 bias; con BatchNorm 3 pesi, e peso e scostamento per 3 BN
        for bn, attesi in ((False, 6), (True, 9)):
            torch.manual_seed(0)
            rete = ReteDueRami(bn).eval()
            with torch.no_grad():
                uguali = rete(x, x)
                # |f_a - f_b| = 0: il logit e' lo stesso per ogni coppia identica
                self.assertTrue(torch.allclose(uguali, uguali[0].expand(3)))
            nomi = [n for n, _ in rete.named_parameters() if n.startswith("ramo.")]
            self.assertEqual(len(nomi), attesi, nomi)


class TestAugmentation(unittest.TestCase):
    def test_resta_binaria_e_conserva_la_forma(self):
        x = torch.zeros(4, 1, 192, 384)
        x[:, :, 80:110, 150:240] = 1
        y = aumenta(x, torch.Generator().manual_seed(1))
        self.assertEqual(y.shape, x.shape)
        self.assertTrue(set(torch.unique(y).tolist()) <= {0.0, 1.0})
        # trasformazioni piccole: l'inchiostro non sparisce e non raddoppia
        r = y.sum(dim=(1, 2, 3)) / x.sum(dim=(1, 2, 3))
        self.assertTrue(((r > 0.85) & (r < 1.15)).all(), r)

    def test_dipende_solo_dal_seed(self):
        x = (torch.rand(4, 1, 64, 128) > 0.8).float()
        y1 = aumenta(x, torch.Generator().manual_seed(7))
        y2 = aumenta(x, torch.Generator().manual_seed(7))
        self.assertTrue(torch.equal(y1, y2))


class TestSelezioneSuiFirmatariDiTraining(unittest.TestCase):
    def setUp(self):
        self.split = ds.carica_split()

    def test_gruppi_disgiunti_e_completi(self):
        resto, interni = ds.firmatari_interni(self.split, 7, 42)
        tutti = sorted(int(s) for s in self.split["train_images"])
        self.assertEqual(len(interni), 7)
        self.assertFalse(set(resto) & set(interni))
        self.assertEqual(sorted(resto + interni), tutti)

    def test_le_coppie_non_escono_dal_gruppo(self):
        resto, interni = ds.firmatari_interni(self.split, 7, 42)
        for gruppo in (resto, interni):
            pools = all_training_pairs(ds.sottoinsieme(self.split, gruppo))
            firmatari = {s for pool in pools.values() for p in pool
                         for s in (p.signer_a, p.signer_b)}
            self.assertEqual(firmatari, set(gruppo))

    def test_solo_firmatari_di_training(self):
        val = [int(s) for s in self.split["val_enrollment"]][:1]
        with self.assertRaises(AssertionError):
            ds.sottoinsieme(self.split, val)


if __name__ == "__main__":
    unittest.main()
