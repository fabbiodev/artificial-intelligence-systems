"""Однократная загрузка; обучение выполняется без сетевых обращений."""
import argparse
import hashlib
import ssl
import urllib.request
import zipfile
from pathlib import Path

from common.runtime import DATA, save_json
from torchvision.datasets import MNIST
import truststore

TEXT_URL = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'
PEOPLE_URL = 'https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip'


def download(url, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return
    temporary = destination.with_suffix(destination.suffix + '.part')
    print(f'Download: {url}', flush=True)
    request = urllib.request.Request(url, headers={'User-Agent': 'ai-systems-labs/1.0'})
    context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    with urllib.request.urlopen(request, timeout=120, context=context) as response, temporary.open('wb') as target:
        while chunk := response.read(1024 * 1024):
            target.write(chunk)
    temporary.replace(destination)


def prepare_mnist():
    for train in (True, False):
        dataset = MNIST(DATA, train=train, download=True)
        print(f'MNIST {"train" if train else "test"}: {len(dataset)}', flush=True)


def prepare_text():
    target = DATA / 'tinyshakespeare' / 'input.txt'
    download(TEXT_URL, target)
    text = target.read_text(encoding='utf-8')
    if len(text) < 10000:
        raise ValueError('Текстовый датасет слишком мал или повреждён.')
    print(f'Tiny Shakespeare: {len(text)} characters', flush=True)


def prepare_people():
    archive_path = DATA / 'PennFudanPed.zip'
    download(PEOPLE_URL, archive_path)
    with zipfile.ZipFile(archive_path) as archive:
        root = DATA.resolve()
        for member in archive.infolist():
            target = (root / member.filename).resolve()
            # архив не должен записывать данные за пределами папки
            if not target.is_relative_to(root):
                raise ValueError('Архив содержит путь вне папки данных.')
        archive.extractall(root)
    images = sorted((DATA / 'PennFudanPed' / 'PNGImages').glob('*.png'))
    masks = DATA / 'PennFudanPed' / 'PedMasks'
    if len(images) != 170 or any(not (masks / f'{p.stem}_mask.png').exists() for p in images):
        raise ValueError('Penn-Fudan: ожидалось 170 пар изображение/маска.')
    print(f'Penn-Fudan: {len(images)} pairs', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['all', 'mnist', 'text', 'people'], default='all')
    args = parser.parse_args()
    tasks = {'mnist': prepare_mnist, 'text': prepare_text, 'people': prepare_people}
    for name, task in tasks.items():
        if args.dataset in ('all', name):
            task()
    files = sorted(p for p in DATA.rglob('*') if p.is_file() and p.suffix != '.part')
    manifest = {str(p.relative_to(DATA)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    save_json(DATA / 'manifest.json', {k: v for k, v in manifest.items() if k != 'manifest.json'})


if __name__ == '__main__':
    main()
