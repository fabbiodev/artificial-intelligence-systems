"""ЛР 4: U-Net для семантической сегментации пешеходов Penn-Fudan."""
import argparse
import copy
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from common.runtime import DATA, results_dir, configure, positive_int, save_history, save_json, split_indices


class PedestrianDataset(Dataset):
    def __init__(self, root, indices, size=160, augment=False):
        paths = sorted((Path(root) / 'PNGImages').glob('*.png'))
        if not paths:
            raise FileNotFoundError('Сначала запустите python prepare_data.py --dataset people')
        if size < 16 or size % 8:
            raise ValueError('Размер должен быть >= 16 и делиться на 8.')
        self.augment = augment
        self.samples, self.names = [], []
        for index in indices:
            image_path = paths[index]
            mask_path = Path(root) / 'PedMasks' / f'{image_path.stem}_mask.png'
            with Image.open(image_path) as source:
                image = np.array(source.convert('RGB').resize((size, size), Image.Resampling.BILINEAR))
            with Image.open(mask_path) as source:
                # сохраняем классы при уменьшении и объединяем экземпляры
                mask = np.array(source.resize((size, size), Image.Resampling.NEAREST)) > 0
            x = torch.from_numpy(image.copy()).permute(2, 0, 1).float() / 255
            y = torch.from_numpy(mask.copy()).unsqueeze(0).float()
            self.samples.append((x, y))
            self.names.append(image_path.name)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        x, y = self.samples[index]
        if self.augment and torch.rand(()) < 0.5:
            # отражаем пару одним решением, чтобы разметка не сместилась
            x, y = x.flip(-1), y.flip(-1)
        return x, y


def conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1), nn.GroupNorm(4, out_channels), nn.ReLU(),
        nn.Conv2d(out_channels, out_channels, 3, padding=1), nn.GroupNorm(4, out_channels), nn.ReLU(),
    )


class UNet(nn.Module):
    def __init__(self, base=16):
        super().__init__()
        self.enc1 = conv_block(3, base)
        self.enc2 = conv_block(base, base * 2)
        self.enc3 = conv_block(base * 2, base * 4)
        self.bridge = conv_block(base * 4, base * 8)
        self.dec3 = conv_block(base * 12, base * 4)
        self.dec2 = conv_block(base * 6, base * 2)
        self.dec1 = conv_block(base * 3, base)
        self.head = nn.Conv2d(base, 1, 1)

    def forward(self, images):
        e1 = self.enc1(images)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        center = self.bridge(F.max_pool2d(e3, 2))
        # объединяем увеличенные признаки с деталями кодировщика
        d3 = self.dec3(torch.cat([F.interpolate(center, size=e3.shape[-2:], mode='bilinear', align_corners=False), e3], 1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, size=e2.shape[-2:], mode='bilinear', align_corners=False), e2], 1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode='bilinear', align_corners=False), e1], 1))
        return self.head(d1)


def segmentation_loss(logits, targets):
    bce = F.binary_cross_entropy_with_logits(logits, targets)
    probabilities = logits.sigmoid().flatten(1)
    targets = targets.flatten(1)
    dice = (2 * (probabilities * targets).sum(1) + 1) / (probabilities.sum(1) + targets.sum(1) + 1)
    return bce + (1 - dice).mean()


def binary_scores(true_positive, false_positive, false_negative):
    union = true_positive + false_positive + false_negative
    denominator = 2 * true_positive + false_positive + false_negative
    return {'iou': true_positive / union if union else 1.0,
            'dice': 2 * true_positive / denominator if denominator else 1.0}


def segmentation_epoch(model, loader, device, optimizer=None):
    model.train(optimizer is not None)
    total_loss, total, tp, fp, fn = 0.0, 0, 0, 0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for images, masks in loader:
            images, masks = images.to(device), masks.to(device)
            logits = model(images)
            loss = segmentation_loss(logits, masks)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            predicted, truth = logits.detach() > 0, masks > 0.5
            # накапливаем пиксели, а не средние метрики отдельных батчей
            tp += (predicted & truth).sum().item()
            fp += (predicted & ~truth).sum().item()
            fn += (~predicted & truth).sum().item()
            total_loss += loss.detach().item() * len(images)
            total += len(images)
    return {'loss': total_loss / total, **binary_scores(tp, fp, fn)}


@torch.no_grad()
def plot_segmentation(model, dataset, device, output):
    model.eval()
    fig, axes = plt.subplots(5, 4, figsize=(12, 14))
    for row, index in enumerate(range(min(5, len(dataset)))):
        image, mask = dataset[index]
        predicted = model(image.unsqueeze(0).to(device)).sigmoid()[0, 0].cpu().numpy() >= 0.5
        rgb = image.permute(1, 2, 0).numpy()
        overlay = rgb.copy()
        overlay[predicted] = 0.5 * overlay[predicted] + 0.5 * np.array([1, 0, 0])
        for ax, value, title in zip(axes[row], [rgb, mask[0], predicted, overlay],
                                    ['Image', 'Ground truth', 'Prediction', 'Overlay']):
            ax.imshow(value, cmap='gray')
            ax.set_title(title)
            ax.axis('off')
    fig.tight_layout()
    fig.savefig(output / 'predictions.png', dpi=120)
    plt.close(fig)


@torch.no_grad()
def predict_image(path, device, output):
    checkpoint = torch.load(output / 'model.pt', map_location=device, weights_only=True)
    model = UNet().to(device)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    size = checkpoint['config']['size']
    with Image.open(path) as source:
        original_size = source.size
        rgb = np.array(source.convert('RGB').resize((size, size), Image.Resampling.BILINEAR))
    tensor = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255
    mask = (model(tensor).sigmoid()[0, 0].cpu().numpy() >= 0.5).astype(np.uint8) * 255
    result = Image.fromarray(mask).resize(original_size, Image.Resampling.NEAREST)
    destination = output / 'predicted_mask.png'
    result.save(destination)
    print(f'Mask: {destination}')


def train(args, device, output):
    if args.size < 16 or args.size % 8:
        raise ValueError('--size должен быть >= 16 и делиться на 8.')
    root = DATA / 'PennFudanPed'
    paths = sorted((root / 'PNGImages').glob('*.png'))
    if not paths:
        raise FileNotFoundError('Сначала запустите python prepare_data.py --dataset people')
    parts = split_indices(len(paths), args.seed)
    datasets = [PedestrianDataset(root, ids, args.size, augment=(i == 0)) for i, ids in enumerate(parts)]
    generator = torch.Generator().manual_seed(args.seed)
    loaders = [DataLoader(ds, batch_size=args.batch_size, shuffle=(i == 0), num_workers=0,
                          generator=generator if i == 0 else None) for i, ds in enumerate(datasets)]
    save_json(output / 'split.json', dict(zip(['train', 'validation', 'test'], [ds.names for ds in datasets])))
    model = UNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=0.0001)
    history, best, best_state, best_epoch = [], -1.0, None, 0
    started = time.monotonic()
    print(f'U-Net: {device}, train/val/test={[len(ds) for ds in datasets]}', flush=True)
    for epoch in range(1, args.epochs + 1):
        training = segmentation_epoch(model, loaders[0], device, optimizer)
        validation = segmentation_epoch(model, loaders[1], device)
        scheduler.step()
        history.append({'epoch': epoch, **{'train_' + k: v for k, v in training.items()},
                        **{'val_' + k: v for k, v in validation.items()}})
        if validation['iou'] > best:
            best, best_epoch = validation['iou'], epoch
            best_state = copy.deepcopy(model.state_dict())
        print(f"Epoch {epoch:2d}: loss={training['loss']:.4f}, val_IoU={validation['iou']:.4f}", flush=True)
    model.load_state_dict(best_state)
    scores = segmentation_epoch(model, loaders[2], device)
    config = {**vars(args), 'device': str(device), 'predict': None}
    torch.save({'state_dict': {k: v.cpu() for k, v in best_state.items()}, 'config': config}, output / 'model.pt')
    save_json(output / 'metrics.json', {'config': config, 'best_epoch': best_epoch,
                                      'best_val_iou': best, 'test': scores,
                                      'seconds': time.monotonic() - started})
    save_history(history, output, ('loss', 'iou', 'dice'))
    plot_segmentation(model, datasets[2], device, output)
    print(f'Test: {scores}; artifacts: {output}', flush=True)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=positive_int, default=50)
    parser.add_argument('--batch-size', type=positive_int, default=8)
    parser.add_argument('--size', type=positive_int, default=160)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--predict', type=str, help='Путь к изображению; сохранить маску без обучения')
    args = parser.parse_args()
    device = configure(args.seed, args.device)
    output = results_dir(4)
    output.mkdir(parents=True, exist_ok=True)
    if args.predict:
        predict_image(Path(args.predict), device, output)
    else:
        train(args, device, output)


if __name__ == '__main__':
    run()
