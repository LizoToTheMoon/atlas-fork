import argparse
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader, Subset
from atlas_ai.model import AtlasNet
from atlas_ai.data import NUM_CLASSES, NUM_INPUT_CHANNELS


def evaluate(model, loader, loss_fn, device, num_classes=NUM_CLASSES):
    model.eval()
    loss_sum = 0.0    # hi chuds
    correct = 0
    total = 0
    per_class_correct = torch.zeros(num_classes, dtype=torch.int64)
    per_class_total = torch.zeros(num_classes, dtype=torch.int64)
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            predictions = logits.argmax(dim=1)
            loss_sum += loss_fn(logits, yb).item() * yb.shape[0]
            correct += (predictions == yb).sum().item()
            total += yb.numel()
            for class_id in range(num_classes):
                target_mask = yb == class_id
                per_class_total[class_id] += target_mask.sum().cpu()
                per_class_correct[class_id] += ((predictions == class_id) & target_mask).sum().cpu()

    recall = torch.where(
        per_class_total > 0,
        per_class_correct.float() / per_class_total.float(),
        torch.zeros_like(per_class_correct, dtype=torch.float32),
    )
    return loss_sum / len(loader.dataset), 100.0 * correct / total, recall

def main():
    parser = argparse.ArgumentParser(description="Train Atlas AI's first neural network.")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--data", default="data/maps.npz",
                        help="training maps: data/maps.npz (generate_data.py) or data/real_maps.npz (fetch_real_data.py)")
    parser.add_argument("--out", default="models/atlas_model.pt",
                        help="where to save the model (e.g. models/atlas_real.pt, so a real-terrain model doesn't replace the other)")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        raise SystemExit("epochs, batch-size, and learning rate must be positive.")

    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit("Dataset not found. Run: python generate_data.py (or python fetch_real_data.py for real terrain)")

    with np.load(data_path) as data:
        if "inputs" not in data or "targets" not in data:
            raise SystemExit("Dataset must contain 'inputs' and 'targets' arrays.")
        x = torch.from_numpy(data["inputs"].astype(np.float32, copy=False))
        y = torch.from_numpy(data["targets"].astype(np.int64, copy=False))
    if x.ndim != 4 or x.shape[1] != NUM_INPUT_CHANNELS or y.ndim != 3:
        raise SystemExit(f"Expected inputs [N,{NUM_INPUT_CHANNELS},H,W] and targets [N,H,W].")
    if x.shape[0] != y.shape[0] or x.shape[2:] != y.shape[1:] or x.shape[0] < 30:
        raise SystemExit("Dataset dimensions do not match or it has fewer than 30 examples.")
    if y.min().item() < 0 or y.max().item() >= NUM_CLASSES:
        raise SystemExit(f"Targets must be class IDs from 0 to {NUM_CLASSES - 1}.")

    torch.manual_seed(args.seed)
    dataset = TensorDataset(x, y)
    generator = torch.Generator().manual_seed(args.seed)
    indices = torch.randperm(len(dataset), generator=generator).tolist()
    test_size = max(1, round(len(dataset) * 0.1))
    val_size = max(1, round(len(dataset) * 0.1))
    train_size = len(dataset) - test_size - val_size
    train_set = Subset(dataset, indices[:train_size])
    val_set = Subset(dataset, indices[train_size:train_size + val_size])
    test_set = Subset(dataset, indices[train_size + val_size:])
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(val_set, batch_size=args.batch_size)
    test_loader = DataLoader(test_set, batch_size=args.batch_size)

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is not available. Use --device cpu or auto.")
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    model = AtlasNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)

    class_counts = torch.bincount(y.reshape(-1), minlength=NUM_CLASSES).to(torch.float32)
    class_weights = torch.sqrt(class_counts.sum() / torch.clamp(class_counts, min=1.0))
    class_weights = torch.clamp(class_weights, max=10.0).to(device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.02)

    print(f"Device: {device} | examples: {len(train_set)} train, {len(val_set)} validation, {len(test_set)} test")
    best_val_loss = float("inf")
    best_epoch = 0
    checkpoint_path = Path(args.out)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        val_loss, val_accuracy, val_recall = evaluate(model, val_loader, loss_fn, device)
        print(f"Epoch {epoch+1}/{args.epochs} | "
              f"loss: {total_loss/len(train_loader):.4f} | "
              f"validation loss: {val_loss:.4f} | validation accuracy: {val_accuracy:.1f}%")
        for class_id in range(NUM_CLASSES):
            print(f"Class {class_id} recall: {val_recall[class_id]:.4f}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            torch.save({
                "model_state_dict": model.cpu().state_dict(),
                "num_classes": NUM_CLASSES,
                "in_channels": NUM_INPUT_CHANNELS,
                "map_size": int(x.shape[-1]),
                "best_epoch": best_epoch,
                "validation_loss": best_val_loss,
                "seed": args.seed,
            }, checkpoint_path)
            model.to(device)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_loss, test_accuracy, test_recall = evaluate(model, test_loader, loss_fn, device)
    print(f"Best epoch: {best_epoch} | held-out test loss: {test_loss:.4f} | test accuracy: {test_accuracy:.1f}%")
    for class_id in range(NUM_CLASSES):
        print(f"Class {class_id} test recall: {test_recall[class_id]:.4f}")
    print(f"Saved best validation checkpoint to {checkpoint_path}")

if __name__ == "__main__":
    main()
