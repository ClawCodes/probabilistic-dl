"""Small MNIST CNN used only for evaluation: its 128-d penultimate features define the space
for KID and feature-space nearest-neighbor distances; its logits give class histograms."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class MNISTClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),                                                     # 32 x 14 x 14
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),                                                     # 64 x 7 x 7
        )
        self.fc = nn.Linear(64 * 7 * 7, 128)
        self.head = nn.Linear(128, 10)

    def features(self, x):
        return F.relu(self.fc(self.conv(x).flatten(1)))

    def forward(self, x):
        return self.head(self.features(x))


def get_classifier(path: Path, x_train, y_train, x_test, y_test, device, epochs: int = 3, seed: int = 0):
    """Load the classifier from `path`, or train it (Adam, cross-entropy) and save it. Returns (model, test acc)."""
    model = MNISTClassifier().to(device)
    if path.exists():
        model.load_state_dict(torch.load(path, map_location=device))
    else:
        torch.manual_seed(seed)
        opt = torch.optim.Adam(model.parameters(), 1e-3)
        for _ in range(epochs):
            model.train()
            for idx in torch.randperm(len(x_train)).split(128):
                loss = F.cross_entropy(model(x_train[idx].to(device)), y_train[idx].to(device))
                opt.zero_grad(); loss.backward(); opt.step()
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), path)
    model.eval()
    _, logits = embed(model, x_test, device)
    acc = (logits.argmax(1) == y_test).float().mean().item()
    return model, acc


@torch.no_grad()
def embed(model, x, device, batch: int = 1000):
    """(features, logits) on the CPU for images in [-1, 1] (clamped first, for generated samples)."""
    feats, logits = [], []
    for i in range(0, len(x), batch):
        f = model.features(x[i:i + batch].clamp(-1, 1).to(device))
        feats.append(f.cpu()); logits.append(model.head(f).cpu())
    return torch.cat(feats), torch.cat(logits)
