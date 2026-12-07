"""Геометрическая аугментация и сравнение с базовой моделью."""
import json
import matplotlib.pyplot as plt
import torch
from torch.nn import functional as F
from common.runtime import save_json


def augment(images, generator):
    """Независимые для каждой картинки угол, масштаб и сдвиг; без отражений цифр."""
    count = len(images)
    draws = torch.rand(count, 4, device=images.device, generator=generator)
    angles = (draws[:, 0] * 2 - 1) * (10 * torch.pi / 180)
    scale = 0.9 + 0.2 * draws[:, 1]
    theta = torch.zeros(count, 2, 3, device=images.device)
    theta[:, 0, 0] = angles.cos() / scale
    theta[:, 0, 1] = -angles.sin() / scale
    theta[:, 1, 0] = angles.sin() / scale
    theta[:, 1, 1] = angles.cos() / scale
    # нормированные координаты переводят сдвиг 0,14 в 7 % ширины
    theta[:, :, 2] = (draws[:, 2:] * 2 - 1) * 0.14
    grid = F.affine_grid(theta, images.shape, align_corners=False)
    return F.grid_sample(images, grid, align_corners=False, padding_mode='zeros')


def plot_augmentations(images, generator, output):
    original = images[:8]
    changed = augment(original, generator)
    fig, axes = plt.subplots(2, 8, figsize=(12, 4))
    for row, batch in zip(axes, (original, changed)):
        for ax, sample in zip(row, batch):
            ax.imshow(sample[0].cpu(), cmap='gray', vmin=0, vmax=1)
            ax.axis('off')
    axes[0, 0].set_title('Original')
    axes[1, 0].set_title('Augmented')
    fig.tight_layout()
    fig.savefig(output / 'augmentation.png', dpi=140)
    plt.close(fig)


def compare(baseline, augmented, output):
    same = ('seed', 'epochs', 'batch_size', 'learning_rate', 'split_sha256', 'architecture', 'scheduler')
    if any(baseline['config'][key] != augmented['config'][key] for key in same):
        raise ValueError('Для сравнения ЛР 1 и 2 нужны одинаковые параметры и разбиения.')
    delta = (augmented['test']['accuracy'] - baseline['test']['accuracy']) * 100
    result = {'baseline': baseline['test'], 'augmentation': augmented['test'],
              'accuracy_gain_percentage_points': delta, 'improved': delta > 0}
    save_json(output / 'comparison.json', result)
    fig, ax = plt.subplots(figsize=(7, 5))
    values = [baseline['test']['accuracy'] * 100, augmented['test']['accuracy'] * 100]
    bars = ax.bar(['Without augmentation', 'With augmentation'], values, color=['steelblue', 'seagreen'])
    ax.bar_label(bars, fmt='%.2f%%')
    ax.set(ylabel='Test accuracy, %', ylim=(min(values) - 1, 100), title=f'Accuracy gain: {delta:+.2f} pp')
    fig.tight_layout()
    fig.savefig(output / 'comparison.png', dpi=140)
    plt.close(fig)
    print(json.dumps(result, indent=2), flush=True)
