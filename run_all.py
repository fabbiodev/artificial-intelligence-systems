"""Подготовить данные и последовательно обучить модели лабораторных."""
import argparse
import subprocess
import sys
from common import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--skip-download', action='store_true')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    args = parser.parse_args()
    if not args.skip_download:
        subprocess.run([sys.executable, '-u', str(ROOT / 'prepare_data.py')], cwd=ROOT, check=True)
    for number in range(1, 5):
        subprocess.run([sys.executable, '-u', '-m', f'lab{number}.main', '--device', args.device], cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
