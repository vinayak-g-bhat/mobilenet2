"""
Train the FP32 MobileNet-v2 baseline on CIFAR-10 (same setup as mobilenet2_quant.ipynb).

  python train.py --download                 # 200 epochs, saves mobilenetv2_cifar10_v4.pth
  python train.py --epochs 1 --out tmp.pth   # quick smoke test

Setup: RandomCrop(32, pad 4) + HorizontalFlip + Normalize + Cutout(1 x 16px);
SGD (momentum 0.9, Nesterov, weight decay 1e-4), lr 0.1, cosine schedule to 0,
batch size 128, label = cross-entropy, dropout 0.0, width multiplier 1.0.
Writes per-epoch loss/accuracy to results/train_history.csv and results/train_curves.png.
"""
import argparse
import csv
import os

import torch
import torch.nn as nn

from dataloader import GetCifar10
from mobilenetv2 import MobileNetV2
from utils import evaluate, get_device, set_seed


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for data, target in loader:
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        outputs = model(data)
        loss = criterion(outputs, target)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * target.size(0)
        correct += outputs.argmax(1).eq(target).sum().item()
        total += target.size(0)
    return running_loss / total, 100.0 * correct / total  # train acc on augmented batches


@torch.no_grad()
def test_loss(model, loader, criterion, device):
    model.eval()
    loss, total = 0.0, 0
    for data, target in loader:
        data, target = data.to(device), target.to(device)
        loss += criterion(model(data), target).item() * target.size(0)
        total += target.size(0)
    return loss / total


def plot_curves(history, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = [h["epoch"] for h in history]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.plot(ep, [h["train_loss"] for h in history], label="train")
    a1.plot(ep, [h["test_loss"] for h in history], label="test")
    a1.set_xlabel("epoch"); a1.set_ylabel("cross-entropy loss"); a1.legend(); a1.grid(alpha=0.3)
    a2.plot(ep, [h["train_acc"] for h in history], label="train (augmented)")
    a2.plot(ep, [h["test_acc"] for h in history], label="test")
    a2.set_xlabel("epoch"); a2.set_ylabel("top-1 accuracy (%)"); a2.legend(); a2.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data", default="./data")
    p.add_argument("--download", action="store_true")
    p.add_argument("--out", default="mobilenetv2_cifar10_v4.pth")
    p.add_argument("--results", default="results")
    args = p.parse_args()

    set_seed(args.seed)
    device = get_device()
    os.makedirs(args.results, exist_ok=True)
    train_loader, test_loader = GetCifar10(args.batch_size, args.download, args.data)

    model = MobileNetV2(num_classes=10, dropout=args.dropout).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9,
                                weight_decay=args.weight_decay, nesterov=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=0.0)

    history = []
    for epoch in range(args.epochs):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        te_acc = evaluate(model, test_loader, device)
        te_loss = test_loss(model, test_loader, criterion, device)
        scheduler.step()
        history.append(dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc, test_loss=te_loss,
                            test_acc=te_acc, lr=optimizer.param_groups[0]["lr"]))
        print(f"Epoch {epoch} - Train_Loss: {tr_loss:.4f} , Train_acc: {tr_acc:.2f}, "
              f"Test_Loss: {te_loss:.4f}, Test_acc : {te_acc:.2f}", flush=True)
        with open(os.path.join(args.results, "train_history.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(history[0]))
            w.writeheader(); w.writerows(history)

    torch.save(model.state_dict(), args.out)
    plot_curves(history, os.path.join(args.results, "train_curves.png"))
    print(f"Final test accuracy {history[-1]['test_acc']:.2f}%  saved {args.out}")


if __name__ == "__main__":
    main()
