"""
GPT From Your Own Layers: Tiny Shakespeare

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - load_data
import os
import tempfile
import urllib.request
from pathlib import Path

import torch


def load_data(train_frac: float = 0.9):
    """Return (chars, encode, decode, train_data, val_data) for Tiny Shakespeare, one id per character."""

    URL = (
        'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'
    )
    FILENAME = 'tinyshakespeare.txt'

    p = Path(tempfile.gettempdir()) / FILENAME

    urllib.request.urlretrieve(URL, p)
    with p.open(encoding='UTF-8') as f:
        text = f.read()

    chars = sorted(set(text))
    itos = dict(enumerate(chars))
    stoi = {ch: i for i, ch in itos.items()}

    def encode(s: str):
        return [stoi[c] for c in s]

    def decode(ids: list[int]):
        return ''.join(itos[i] for i in ids)

    data = torch.tensor(encode(text), dtype=torch.long)
    n = int(train_frac * len(data))
    return chars, encode, decode, data[:n], data[n:]

# Step 2 - get_batch
import torch
from torch import Generator, Tensor


def get_batch(data: Tensor, block_size: int, batch_size: int, generator: Generator | None = None):
    """Random (batch_size, block_size) chunks x of data and their next-token targets y."""

    offsets = torch.randint(len(data) - block_size, (batch_size,), generator=generator)
    win = data.unfold(0, block_size + 1, 1)
    buf = torch.index_select(win, 0, offsets)
    return buf[:, :-1], buf[:, 1:]

# Step 3 - BigramLanguageModel
import torch
import torch.nn as nn
import torch.nn.functional as F


class BigramLanguageModel(nn.Module):

    def __init__(self, vocab_size: int):
        """One embedding table: row i holds the logits for the token after token i."""

        super().__init__()

        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx: Tensor, targets: Tensor | None = None):
        """Return (logits of shape (B, T, vocab_size), loss or None)."""

        logits = self.token_embedding_table(idx)

        if targets is None:
            return logits, None

        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
        return logits, loss

# Step 4 - generate
import torch
import torch.nn.functional as F


@torch.inference_mode()
def generate(
    model: nn.Module,
    idx: Tensor,
    max_new_tokens: int,
    block_size: int,
    generator: Generator | None = None,
):
    """Append max_new_tokens sampled tokens to idx (B, T), cropping the context to block_size."""

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -block_size:]
        logits, _ = model(idx_cond)
        probs = F.softmax(logits[:, -1, :], dim=-1)
        idx_next = torch.multinomial(probs, num_samples=1, generator=generator)
        idx = torch.cat((idx, idx_next), dim=1)
    return idx

# Step 5 - train
import torch


def train(
    model: nn.Module,
    data: Tensor,
    block_size: int,
    batch_size: int,
    steps: int,
    lr: float = 1e-3,
    generator: Generator | None = None,
):
    """AdamW training on random batches; returns each step's loss as a float."""

    optimizer = torch.optim.AdamW(model.parameters(), lr)
    losses = []
    for _ in range(steps):
        xb, yb = get_batch(data, block_size, batch_size, generator)
        logits, loss = model(xb, yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses

# Step 6 - estimate_loss
import torch


@torch.inference_mode()
def estimate_loss(
    model: nn.Module,
    splits: dict[str, Tensor],
    block_size: int,
    batch_size: int,
    eval_iters: int,
    generator: Generator | None = None,
):
    """Mean loss over eval_iters batches for each named split, in evaluation mode, as floats."""

    model.eval()

    splits_loss = dict()
    for name, data in splits.items():
        l = 0.0
        for _ in range(eval_iters):
            xb, yb = get_batch(data, block_size, batch_size, generator)
            logits, loss = model(xb, yb)
            l += loss.item()
        splits_loss[name] = l / eval_iters

    model.train()

    return splits_loss

# Step 7 - average_past
import torch
import torch.nn.functional as F


def average_past(x: Tensor):
    """Position t of the output is the mean of x[:, :t + 1], computed with a masked softmax and a matrix multiply."""

    return x.cumsum(dim=1) / torch.arange(1, x.shape[1] + 1, dtype=x.dtype)[None, :, None]

# Step 8 - Head (not yet solved)
# TODO: implement

# Step 9 - MultiHeadAttention (not yet solved)
# TODO: implement

# Step 10 - FeedForward (not yet solved)
# TODO: implement

# Step 11 - LayerNorm (not yet solved)
# TODO: implement

# Step 12 - Block (not yet solved)
# TODO: implement

# Step 13 - GPTLanguageModel (not yet solved)
# TODO: implement

