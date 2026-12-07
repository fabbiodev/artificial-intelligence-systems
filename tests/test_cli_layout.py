"""Проверки публичных команд и комплектности лабораторных."""
import subprocess
import sys
import unittest
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


class PublicCommands(unittest.TestCase):
    def test_each_lab_has_valid_report_and_saved_model(self):
        for number in range(1, 5):
            with self.subTest(lab=number):
                folder = ROOT / f'lab{number}'
                self.assertTrue((folder / 'main.py').is_file())
                with ZipFile(folder / 'report.docx') as document:
                    self.assertIn('word/document.xml', document.namelist())
                self.assertGreater((folder / 'results/model.pt').stat().st_size, 1000)

    def test_documented_training_commands_are_available(self):
        for number, option in [(1, '--epochs'), (2, '--epochs'), (3, '--generate'), (4, '--predict')]:
            with self.subTest(lab=number):
                result = subprocess.run([sys.executable, '-m', f'lab{number}.main', '--help'],
                                        cwd=ROOT, capture_output=True, text=True, encoding='utf-8')
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(option, result.stdout)


if __name__ == '__main__':
    unittest.main()
