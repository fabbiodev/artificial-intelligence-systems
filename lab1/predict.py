"""Распознать одну картинку сохранённой моделью ЛР 1 или ЛР 2."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from lab1.main import DigitCNN
from common.runtime import results_dir, configure


def predict(path, lab=2, invert=False, device='auto'):
    device = configure(device=device)
    checkpoint = torch.load(results_dir(lab) / 'model.pt', map_location=device, weights_only=True)
    model = DigitCNN().to(device)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    with Image.open(path) as source:
        image = source.convert('L')
        if invert:
            image = ImageOps.invert(image)
        image = image.resize((28, 28), Image.Resampling.BILINEAR)
        tensor = torch.from_numpy(np.array(image).copy()).float()[None, None].to(device) / 255
    with torch.no_grad():
        probabilities = model(tensor).softmax(1)[0].cpu()
    digit = int(probabilities.argmax())
    return {'digit': digit, 'confidence': float(probabilities[digit]), 'probabilities': probabilities.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path)
    parser.add_argument('--lab', type=int, choices=[1, 2], default=2)
    parser.add_argument('--invert', action='store_true', help='Для чёрной цифры на белом фоне')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    args = parser.parse_args()
    print(json.dumps(predict(args.image, args.lab, args.invert, args.device), indent=2))


if __name__ == '__main__':
    main()
