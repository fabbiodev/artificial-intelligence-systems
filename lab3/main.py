"""ЛР 3: посимвольная GRU, обучаемая с нуля на Tiny Shakespeare."""
import argparse
import copy
import math
import time

import torch
from torch import nn
from torch.nn import functional as F

from common.runtime import DATA, results_dir, configure, positive_int, save_history, save_json


def encode_partitions(text):
    vocab = sorted(set(text))
    mapping = {char: index for index, char in enumerate(vocab)}
    tokens = torch.tensor([mapping[char] for char in text], dtype=torch.long)
    # режем корпус до формирования окон, чтобы части не пересекались
    first, second = int(len(tokens) * 0.8), int(len(tokens) * 0.9)
    return tokens[:first], tokens[first:second], tokens[second:], vocab


class CharGRU(nn.Module):
    def __init__(self, vocab_size, embedding=64, hidden=256, layers=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding)
        self.gru = nn.GRU(embedding, hidden, layers, batch_first=True,
                          dropout=0.15 if layers > 1 else 0)
        self.output = nn.Linear(hidden, vocab_size)

    def forward(self, tokens, state=None):
        sequence, state = self.gru(self.embedding(tokens), state)
        return self.output(sequence), state


def sample_batch(tokens, batch_size, length, generator):
    if len(tokens) <= length:
        raise ValueError('Длина раздела текста должна превышать длину последовательности.')
    starts = torch.randint(len(tokens) - length, (batch_size,), generator=generator)
    positions = starts[:, None] + torch.arange(length + 1)
    windows = tokens[positions.to(tokens.device)]
    # цель сдвинута на один символ относительно входа
    return windows[:, :-1], windows[:, 1:]


@torch.no_grad()
def evaluate_text(model, tokens, batch_size, length, batches=20):
    model.eval()
    # одинаковые окна делают оценки разных шагов сопоставимыми
    generator = torch.Generator().manual_seed(123)
    losses = []
    for _ in range(batches):
        inputs, targets = sample_batch(tokens, batch_size, length, generator)
        logits, _ = model(inputs)
        losses.append(F.cross_entropy(logits.flatten(0, 1), targets.flatten()).item())
    loss = sum(losses) / len(losses)
    return {'loss': loss, 'perplexity': math.exp(loss)}


@torch.no_grad()
def generate(model, vocab, prompt, length, temperature, device):
    if temperature <= 0 or length < 0 or not prompt:
        raise ValueError('Нужны непустая затравка, temperature > 0 и length >= 0.')
    mapping = {char: index for index, char in enumerate(vocab)}
    unknown = sorted(set(prompt) - set(vocab))
    if unknown:
        raise ValueError(f'В затравке есть символы вне словаря: {unknown!r}')
    model.eval()
    inputs = torch.tensor([[mapping[char] for char in prompt]], device=device)
    logits, state = model(inputs)
    result = list(prompt)
    for _ in range(length):
        probabilities = (logits[:, -1] / temperature).softmax(-1)
        token = torch.multinomial(probabilities, 1)
        result.append(vocab[token.item()])
        # продолжаем с прежним скрытым состоянием
        logits, state = model(token, state)
    return ''.join(result)


def load_text_model(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = CharGRU(len(checkpoint['vocab']), **checkpoint['architecture']).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    return model, checkpoint['vocab']


def train(args, device, output):
    source = DATA / 'tinyshakespeare' / 'input.txt'
    if not source.exists():
        raise FileNotFoundError('Сначала запустите python prepare_data.py --dataset text')
    text = source.read_text(encoding='utf-8')
    train_tokens, val_tokens, test_tokens, vocab = encode_partitions(text)
    train_tokens, val_tokens, test_tokens = [x.to(device) for x in (train_tokens, val_tokens, test_tokens)]
    architecture = {'embedding': 64, 'hidden': 256, 'layers': 2}
    model = CharGRU(len(vocab), **architecture).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps, eta_min=0.0002)
    generator = torch.Generator().manual_seed(args.seed)
    history, best_loss, best_state, accumulated = [], float('inf'), None, 0.0
    best_step = 0
    started = time.monotonic()
    print(f'GRU: {device}; chars={len(text)}, vocab={len(vocab)}, steps={args.steps}', flush=True)
    for step in range(1, args.steps + 1):
        model.train()
        inputs, targets = sample_batch(train_tokens, args.batch_size, args.sequence_length, generator)
        optimizer.zero_grad(set_to_none=True)
        logits, _ = model(inputs)
        loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        accumulated += loss.detach().item()
        if step % args.eval_every == 0 or step == args.steps:
            validation = evaluate_text(model, val_tokens, args.batch_size, args.sequence_length)
            span = step - (history[-1]['epoch'] if history else 0)
            row = {'epoch': step, 'train_loss': accumulated / span, 'val_loss': validation['loss']}
            history.append(row)
            accumulated = 0.0
            if validation['loss'] < best_loss:
                best_loss, best_step = validation['loss'], step
                best_state = copy.deepcopy(model.state_dict())
            print(f"Step {step:4d}: loss={row['train_loss']:.4f}, val_loss={validation['loss']:.4f}", flush=True)
    model.load_state_dict(best_state)
    test = evaluate_text(model, test_tokens, args.batch_size, args.sequence_length, batches=50)
    config = {**vars(args), 'device': str(device)}
    torch.save({'state_dict': {k: v.cpu() for k, v in best_state.items()}, 'vocab': vocab,
                'architecture': architecture, 'config': config}, output / 'model.pt')
    save_json(output / 'vocabulary.json', vocab)
    save_json(output / 'metrics.json', {
        'config': config, 'best_step': best_step, 'best_val_loss': best_loss, 'test': test,
        'characters': {'train': len(train_tokens), 'validation': len(val_tokens), 'test': len(test_tokens)},
        'seconds': time.monotonic() - started,
    })
    save_history(history, output)
    samples = []
    for temperature in (0.5, 0.8, 1.0):
        torch.manual_seed(args.seed)
        generated = generate(model, vocab, args.prompt, args.length, temperature, device)
        samples.append(f'=== temperature={temperature}; prompt={args.prompt!r} ===\n{generated}')
    (output / 'samples.txt').write_text('\n\n'.join(samples), encoding='utf-8')
    print(f'Test perplexity={test["perplexity"]:.3f}; artifacts: {output}', flush=True)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=positive_int, default=3000)
    parser.add_argument('--batch-size', type=positive_int, default=64)
    parser.add_argument('--sequence-length', type=positive_int, default=128)
    parser.add_argument('--eval-every', type=positive_int, default=100)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--generate', action='store_true', help='Генерировать из сохранённых весов без обучения')
    parser.add_argument('--prompt', default='ROMEO:\n')
    parser.add_argument('--length', type=positive_int, default=1000)
    parser.add_argument('--temperature', type=float, default=0.8)
    args = parser.parse_args()
    device = configure(args.seed, args.device)
    output = results_dir(3)
    output.mkdir(parents=True, exist_ok=True)
    if args.generate:
        model, vocab = load_text_model(output / 'model.pt', device)
        generated = generate(model, vocab, args.prompt, args.length, args.temperature, device)
        (output / 'generated.txt').write_text(generated, encoding='utf-8')
        print(generated)
    else:
        train(args, device, output)


if __name__ == '__main__':
    run()
