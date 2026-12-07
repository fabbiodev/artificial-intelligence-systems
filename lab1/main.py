"""ЛР 1-2: одна CNN и одинаковое разбиение MNIST, с аугментацией и без."""
import argparse
import copy
import json
import time

import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.datasets import MNIST

from lab2.augmentation import augment, compare, plot_augmentations

from common.runtime import DATA, results_dir, configure, fingerprint, positive_int, save_history, save_json


class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(32 * 7 * 7, 64), nn.ReLU(),
            nn.Dropout(0.25), nn.Linear(64, 10),
        )

    def forward(self, images):
        return self.layers(images)





def load_data(seed, max_train, device):
    if max_train < 0:
        raise ValueError('--max-train должен быть неотрицательным.')
    try:
        source = MNIST(DATA, train=True, download=False)
        test = MNIST(DATA, train=False, download=False)
    except RuntimeError as error:
        raise FileNotFoundError('Сначала запустите python prepare_data.py --dataset mnist') from error
    order = torch.randperm(len(source), generator=torch.Generator().manual_seed(seed))
    # откладываем валидацию до любого обучения
    train_ids, val_ids = order[5000:], order[:5000]
    if max_train:
        train_ids = train_ids[:max_train]
    images = source.data.unsqueeze(1).to(device, dtype=torch.float32) / 255
    labels = source.targets.to(device)
    train = images[train_ids], labels[train_ids]
    val = images[val_ids], labels[val_ids]
    test_data = test.data.unsqueeze(1).to(device, dtype=torch.float32) / 255, test.targets.to(device)
    split = {'train': train_ids.tolist(), 'validation': val_ids.tolist()}
    return train, val, test_data, fingerprint(split)


@torch.no_grad()
def evaluate(model, data, batch_size):
    model.eval()
    images, targets = data
    predictions, losses = [], []
    for start in range(0, len(images), batch_size):
        logits = model(images[start:start + batch_size])
        losses.append(F.cross_entropy(logits, targets[start:start + batch_size], reduction='sum'))
        predictions.append(logits.argmax(1))
    predictions = torch.cat(predictions)
    return {
        'loss': torch.stack(losses).sum().item() / len(images),
        'accuracy': (predictions == targets).float().mean().item(),
    }, predictions.cpu()


def train_epoch(model, data, optimizer, batch_size, order_rng, augmentation_rng=None):
    model.train()
    images, labels = data
    order = torch.randperm(len(images), generator=order_rng)
    loss_sum, correct = 0.0, 0
    for indices in order.split(batch_size):
        x, y = images[indices], labels[indices]
        if augmentation_rng is not None:
            x = augment(x, augmentation_rng)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        optimizer.step()
        loss_sum += loss.detach().item() * len(indices)
        correct += (logits.detach().argmax(1) == y).sum().item()
    return {'loss': loss_sum / len(images), 'accuracy': correct / len(images)}


def plot_predictions(images, targets, predictions, output):
    indices = torch.randperm(len(images), generator=torch.Generator().manual_seed(7))[:16]
    fig, axes = plt.subplots(4, 4, figsize=(9, 9))
    for ax, index in zip(axes.flat, indices):
        truth, predicted = int(targets[index]), int(predictions[index])
        ax.imshow(images[index, 0].cpu(), cmap='gray')
        ax.set_title(f'True: {truth}; predicted: {predicted}', color='green' if truth == predicted else 'red')
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(output / 'predictions.png', dpi=140)
    plt.close(fig)
    matrix = torch.bincount(targets.cpu() * 10 + predictions, minlength=100).reshape(10, 10)
    fig, ax = plt.subplots(figsize=(7, 6))
    chart = ax.imshow(matrix.numpy(), cmap='Blues')
    for i in range(10):
        for j in range(10):
            ax.text(j, i, str(int(matrix[i, j])), ha='center', va='center', fontsize=7,
                    color='white' if matrix[i, j] > matrix.max() / 2 else 'black')
    ax.set(xticks=range(10), yticks=range(10), xlabel='Predicted', ylabel='True')
    fig.colorbar(chart, ax=ax)
    fig.tight_layout()
    fig.savefig(output / 'confusion_matrix.png', dpi=140)
    plt.close(fig)








def run(augmented=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=positive_int, default=30)
    parser.add_argument('--batch-size', type=positive_int, default=256)
    parser.add_argument('--max-train', type=int, default=0, help='0 = все 55 000 тренировочных изображений')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    args = parser.parse_args()
    device = configure(args.seed, args.device)
    output = results_dir(2 if augmented else 1)
    output.mkdir(parents=True, exist_ok=True)
    baseline_path = results_dir(1) / 'metrics.json'
    if augmented and not baseline_path.exists():
        raise FileNotFoundError('Сначала запустите python -m lab1.main с теми же параметрами.')
    train, val, test, split_hash = load_data(args.seed, args.max_train, device)
    config = {**vars(args), 'device': str(device), 'learning_rate': 0.001,
              'architecture': 'DigitCNN-16-32-64', 'split_sha256': split_hash,
              'scheduler': 'cosine-0.001-to-0.0001',
              'augmentation': augmented, 'train_count': len(train[0]), 'val_count': len(val[0])}
    baseline = json.loads(baseline_path.read_text()) if augmented else None
    if baseline is not None:
        for key in ('seed', 'epochs', 'batch_size', 'learning_rate', 'split_sha256', 'architecture', 'scheduler'):
            if baseline['config'][key] != config[key]:
                raise ValueError(f'Параметр {key} отличается от ЛР 1. Используйте одинаковые настройки.')
    model = DigitCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=0.0001)
    # аугментация не должна менять порядок обучающих примеров
    order_rng = torch.Generator().manual_seed(args.seed + 1)
    augmentation_rng = torch.Generator(device=device).manual_seed(args.seed + 2) if augmented else None
    if augmented:
        preview_rng = torch.Generator(device=device).manual_seed(99)
        plot_augmentations(train[0], preview_rng, output)
    history, best, best_state, best_epoch = [], -1.0, None, 0
    started = time.monotonic()
    print(f'{output.name}: {device}, train={len(train[0])}, validation={len(val[0])}', flush=True)
    for epoch in range(1, args.epochs + 1):
        training = train_epoch(model, train, optimizer, args.batch_size, order_rng, augmentation_rng)
        validation, _ = evaluate(model, val, args.batch_size)
        scheduler.step()
        row = {'epoch': epoch, **{'train_' + k: v for k, v in training.items()},
               **{'val_' + k: v for k, v in validation.items()}}
        history.append(row)
        if validation['accuracy'] > best:
            best, best_epoch = validation['accuracy'], epoch
            # копия весов не изменится на следующих эпохах
            best_state = copy.deepcopy(model.state_dict())
        print(f"Epoch {epoch:2d}: loss={training['loss']:.4f}, val_acc={validation['accuracy']:.4%}", flush=True)
    model.load_state_dict(best_state)
    scores, predictions = evaluate(model, test, args.batch_size)
    checkpoint = {'state_dict': {k: v.cpu() for k, v in best_state.items()}, 'config': config}
    torch.save(checkpoint, output / 'model.pt')
    metrics = {'config': config, 'best_epoch': best_epoch, 'best_val_accuracy': best,
               'test': scores, 'test_count': len(test[0]), 'seconds': time.monotonic() - started}
    save_json(output / 'metrics.json', metrics)
    save_history(history, output, ('loss', 'accuracy'))
    plot_predictions(*test, predictions, output)
    if augmented:
        compare(baseline, metrics, output)
    print(f"Test accuracy: {scores['accuracy']:.4%}; artifacts: {output}", flush=True)


if __name__ == '__main__':
    run()
