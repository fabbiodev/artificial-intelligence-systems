"""Общие настройки воспроизводимости и сохранения результатов."""
import hashlib
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from common import ROOT

DATA = ROOT / 'data'
def results_dir(lab):
    return ROOT / f'lab{lab}' / 'results'



def configure(seed=42, device='auto'):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    selected = 'cuda' if torch.cuda.is_available() else 'cpu'
    selected = selected if device == 'auto' else device
    if selected == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA недоступна. Используйте --device cpu.')
    return torch.device(selected)


def split_indices(count, seed, fractions=(0.7, 0.15)):
    if count < 3 or min(fractions) <= 0 or sum(fractions) >= 1:
        raise ValueError('Нужны три непустые выборки и допустимые доли.')
    indices = list(range(count))
    random.Random(seed).shuffle(indices)
    first = int(count * fractions[0])
    second = first + int(count * fractions[1])
    parts = indices[:first], indices[first:second], indices[second:]
    if not all(parts):
        raise ValueError('Слишком мало примеров для трёх выборок.')
    return parts


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def save_history(history, output, keys=('loss',)):
    save_json(output / 'history.json', history)
    fig, axes = plt.subplots(1, len(keys), figsize=(6 * len(keys), 4), squeeze=False)
    for ax, key in zip(axes[0], keys):
        for prefix, label in [('train_', 'train'), ('val_', 'validation')]:
            name = prefix + key
            if name in history[0]:
                ax.plot([row['epoch'] for row in history], [row[name] for row in history], label=label)
        ax.set(xlabel='Epoch', ylabel=key, title=key)
        ax.legend()
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / 'training.png', dpi=140)
    plt.close(fig)


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise ValueError('Значение должно быть положительным.')
    return number
