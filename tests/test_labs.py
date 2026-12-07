"""Проверки поведения: разбиение данных, маски, метрики, обучение и генерация."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from lab1.main import DigitCNN
from lab2.augmentation import augment
from common.runtime import split_indices
from lab3.main import CharGRU, encode_partitions, generate, sample_batch
from lab4.main import UNet, binary_scores, PedestrianDataset, segmentation_loss


class DataContracts(unittest.TestCase):
    def test_split_is_reproducible_complete_and_disjoint(self):
        parts = split_indices(170, 42, (0.7, 0.15))
        self.assertEqual(parts, split_indices(170, 42, (0.7, 0.15)))
        self.assertEqual([len(x) for x in parts], [118, 25, 27])
        self.assertEqual(sorted(sum(parts, [])), list(range(170)))
        self.assertFalse(set(parts[0]) & set(parts[1]))
        self.assertFalse(set(parts[0]) & set(parts[2]))

    def test_text_validation_does_not_enter_training(self):
        train, val, test, vocab = encode_partitions('a' * 80 + 'b' * 10 + 'c' * 10)
        self.assertEqual(len(train), 80)
        self.assertEqual(len(val), 10)
        self.assertEqual(len(test), 10)
        self.assertEqual(set(train.tolist()), {vocab.index('a')})
        self.assertEqual(set(val.tolist()), {vocab.index('b')})
        self.assertEqual(set(test.tolist()), {vocab.index('c')})

    def test_missing_segmentation_data_has_actionable_error(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(FileNotFoundError, 'prepare_data'):
                PedestrianDataset(Path(folder), [0], size=32)

    def test_binary_metrics_penalize_empty_prediction(self):
        self.assertEqual(binary_scores(0, 0, 10), {'iou': 0.0, 'dice': 0.0})
        self.assertEqual(binary_scores(10, 0, 0), {'iou': 1.0, 'dice': 1.0})

    def test_binary_metrics_use_foreground(self):
        scores = binary_scores(6, 2, 4)
        self.assertAlmostEqual(scores['iou'], 0.5)
        self.assertAlmostEqual(scores['dice'], 12 / 18)

    def test_mask_instances_become_binary_and_pair_with_image(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'PNGImages').mkdir()
            (root / 'PedMasks').mkdir()
            mask = np.zeros((32, 32), dtype=np.uint8)
            mask[4:16, 5:20] = 2
            mask[20:28, 22:30] = 7
            image = np.repeat((mask > 0)[:, :, None], 3, axis=2).astype(np.uint8) * 255
            Image.fromarray(image).save(root / 'PNGImages' / 'person.png')
            Image.fromarray(mask).save(root / 'PedMasks' / 'person_mask.png')
            dataset = PedestrianDataset(root, [0], size=32, augment=True)
            for _ in range(10):
                x, y = dataset[0]
                self.assertEqual(set(y.unique().tolist()), {0.0, 1.0})
                self.assertTrue(torch.equal(x[0], y[0]))

    def test_text_inputs_and_targets_are_shifted_one_character(self):
        tokens = torch.arange(100)
        x, y = sample_batch(tokens, 4, 8, torch.Generator().manual_seed(7))
        self.assertTrue(torch.equal(x + 1, y))
        self.assertEqual(tuple(x.shape), (4, 8))

    def test_augmentation_is_repeatable_and_keeps_source_unchanged(self):
        source = torch.zeros(4, 1, 28, 28)
        source[:, :, 5:20, 12:16] = 1
        before = source.clone()
        a = augment(source, torch.Generator().manual_seed(5))
        b = augment(source, torch.Generator().manual_seed(5))
        self.assertTrue(torch.equal(a, b))
        self.assertTrue(torch.equal(source, before))
        self.assertFalse(torch.equal(a, source))
        self.assertGreaterEqual(a.min().item(), 0)
        self.assertLessEqual(a.max().item(), 1)


class LearningBehavior(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(2)

    def test_classifier_learns_two_distinct_images(self):
        x = torch.zeros(8, 1, 28, 28)
        x[:4, :, 3:10, :] = 1
        x[4:, :, 18:25, :] = 1
        y = torch.tensor([0] * 4 + [1] * 4)
        model = DigitCNN()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        for _ in range(25):
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
        model.eval()
        self.assertTrue(torch.equal(model(x).argmax(1), y))

    def test_unet_learns_foreground_instead_of_all_background(self):
        image = torch.zeros(2, 3, 32, 32)
        mask = torch.zeros(2, 1, 32, 32)
        image[:, :, 8:24, 10:22] = 1
        mask[:, :, 8:24, 10:22] = 1
        model = UNet(base=4)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        initial = segmentation_loss(model(image), mask).item()
        for _ in range(40):
            optimizer.zero_grad()
            loss = segmentation_loss(model(image), mask)
            loss.backward()
            optimizer.step()
        model.eval()
        predicted = model(image) > 0
        truth = mask.bool()
        tp = (predicted & truth).sum().item()
        fp = (predicted & ~truth).sum().item()
        fn = (~predicted & truth).sum().item()
        self.assertGreater(binary_scores(tp, fp, fn)['dice'], 0.9)
        self.assertLess(segmentation_loss(model(image), mask).item(), initial * 0.5)

    def test_gru_learns_next_character_and_generates_required_length(self):
        model = CharGRU(3, embedding=8, hidden=16, layers=1)
        x = torch.tensor([[0, 1, 2] * 8] * 4)
        y = torch.tensor([[1, 2, 0] * 8] * 4)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
        for _ in range(40):
            optimizer.zero_grad()
            logits, _ = model(x)
            loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), y.flatten())
            loss.backward()
            optimizer.step()
        result = generate(model, ['a', 'b', 'c'], 'a', 20, 0.1, torch.device('cpu'))
        self.assertEqual(result, ('abc' * 7)[:21])
        with self.assertRaisesRegex(ValueError, 'словаря'):
            generate(model, ['a', 'b', 'c'], 'z', 1, 1, torch.device('cpu'))


if __name__ == '__main__':
    unittest.main()
