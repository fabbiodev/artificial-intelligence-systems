"""Интеграционные проверки фактически обученных весов; без них пропускаются."""
import json
import unittest

import torch
from torchvision.datasets import MNIST

from lab1.main import DigitCNN, evaluate
from common.runtime import DATA, results_dir, configure
from lab4.main import UNet, PedestrianDataset, segmentation_epoch
from lab3.main import generate, load_text_model


class SavedModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = configure(42, 'cpu')

    @unittest.skipUnless(all((results_dir(i) / 'model.pt').exists() for i in (1, 2)) and (DATA / 'MNIST').exists(),
                         'Для повторной оценки подготовьте MNIST и веса классификаторов')
    def test_classifier_checkpoints_reproduce_recorded_test_accuracy_on_cpu(self):
        dataset = MNIST(DATA, train=False, download=False)
        data = dataset.data[:, None].float() / 255, dataset.targets
        for lab in (1, 2):
            with self.subTest(lab=lab):
                output = results_dir(lab)
                checkpoint = torch.load(output / 'model.pt', map_location='cpu', weights_only=True)
                model = DigitCNN()
                model.load_state_dict(checkpoint['state_dict'])
                actual, _ = evaluate(model, data, batch_size=256)
                recorded = json.loads((output / 'metrics.json').read_text())
                self.assertAlmostEqual(actual['accuracy'], recorded['test']['accuracy'], places=5)
                self.assertGreater(actual['accuracy'], 0.95)
        comparison = json.loads((results_dir(2) / 'comparison.json').read_text())
        measured_gain = (comparison['augmentation']['accuracy'] - comparison['baseline']['accuracy']) * 100
        self.assertAlmostEqual(measured_gain, comparison['accuracy_gain_percentage_points'])

    @unittest.skipUnless((results_dir(3) / 'model.pt').exists(), 'Сначала обучите ЛР 3')
    def test_text_checkpoint_generates_on_cpu_without_training(self):
        model, vocab = load_text_model(results_dir(3) / 'model.pt', self.device)
        prompt = 'ROMEO:'
        result = generate(model, vocab, prompt, 80, 0.8, self.device)
        self.assertTrue(result.startswith(prompt))
        self.assertEqual(len(result), len(prompt) + 80)
        self.assertLessEqual(set(result), set(vocab))
        self.assertGreater(len(set(result[len(prompt):])), 5)

    @unittest.skipUnless((results_dir(4) / 'model.pt').exists() and (DATA / 'PennFudanPed').exists(), 'Для повторной оценки подготовьте Penn-Fudan и веса U-Net')
    def test_segmentation_checkpoint_reproduces_held_out_metrics_on_cpu(self):
        output = results_dir(4)
        checkpoint = torch.load(output / 'model.pt', map_location='cpu', weights_only=True)
        model = UNet()
        model.load_state_dict(checkpoint['state_dict'])
        split = json.loads((output / 'split.json').read_text())
        self.assertFalse(set(split['train']) & set(split['validation']))
        self.assertFalse(set(split['train']) & set(split['test']))
        self.assertFalse(set(split['validation']) & set(split['test']))
        self.assertEqual(len(set(sum(split.values(), []))), 170)
        root = DATA / 'PennFudanPed'
        names = [path.name for path in sorted((root / 'PNGImages').glob('*.png'))]
        indices = [names.index(name) for name in split['test']]
        dataset = PedestrianDataset(root, indices, checkpoint['config']['size'])
        loader = torch.utils.data.DataLoader(dataset, batch_size=8)
        actual = segmentation_epoch(model, loader, self.device)
        recorded = json.loads((output / 'metrics.json').read_text())
        for metric in ('iou', 'dice'):
            self.assertAlmostEqual(actual[metric], recorded['test'][metric], delta=0.0005)
        self.assertGreater(actual['iou'], 0.5)


if __name__ == '__main__':
    unittest.main()
