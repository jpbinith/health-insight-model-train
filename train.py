from pathlib import Path
import os, json, random
import numpy as np
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms, models
from sklearn.metrics import classification_report, confusion_matrix

# =====================
# PATHS (keep only ONE DATA_ROOT)
# Points to .../skin-app/skin-app/data/SkinDisease (must contain train/ and test/)
DATA_ROOT = Path(r"C:\Users\akhil\Downloads\skin-app\skin-app\data\SkinDisease")
SAVE_DIR  = Path("../models")
MODEL_NAME = "efficientnet_b0"       # or "mobilenet_v3_large"
# === Tuned config (quick wins) ===
IMG_SIZE      = 256
BATCH_SIZE    = 16
EPOCHS        = 20
FREEZE_EPOCHS = 2         # train head-only for first 2 epochs
LR_HEAD       = 3e-4      # LR while frozen (classifier head only)
LR_FULL       = 1e-4      # LR after unfreezing (full fine-tune)
VAL_FRAC      = 0.15
SEED          = 42
DEVICE        = "cuda" if torch.cuda.is_available() else "cpu"
# =====================

random.seed(SEED); torch.manual_seed(SEED); np.random.seed(SEED)
SAVE_DIR.mkdir(parents=True, exist_ok=True)

def get_transforms():
    train_t = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.85, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.15),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
        transforms.RandomErasing(p=0.25)
    ])
    eval_t = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])
    return train_t, eval_t

def build_model(num_classes):
    if MODEL_NAME == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        in_features = m.classifier[1].in_features
        m.classifier[1] = nn.Linear(in_features, num_classes)
    else:
        m = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V1)
        in_features = m.classifier[-1].in_features
        m.classifier[-1] = nn.Linear(in_features, num_classes)
    return m

def compute_class_weights(ds: datasets.ImageFolder):
    counts = [0]*len(ds.classes)
    for _, y in ds.samples:
        counts[y] += 1
    freqs = np.array(counts, dtype=np.float32) / max(1, sum(counts))
    inv = 1.0 / np.clip(freqs, 1e-8, None)
    inv = inv * (len(inv) / inv.sum())
    return torch.tensor(inv, dtype=torch.float32), counts

def evaluate(model, dl, criterion):
    model.eval()
    total, correct, loss_sum = 0, 0, 0.0
    with torch.no_grad():
        for x,y in dl:
            x,y = x.to(DEVICE), y.to(DEVICE)
            logits = model(x)
            loss = criterion(logits, y)
            loss_sum += loss.item() * x.size(0)
            correct  += (logits.argmax(1) == y).sum().item()
            total    += x.size(0)
    return correct/max(1,total), loss_sum/max(1,total)

def main():
    # Basic path checks (helpful if paths are off)
    assert (DATA_ROOT / "train").exists(), f"Missing: {DATA_ROOT / 'train'}"
    assert (DATA_ROOT / "test").exists(),  f"Missing: {DATA_ROOT / 'test'}"

    train_t, eval_t = get_transforms()

    # Full training set (split into train/val)
    full_train_plain = datasets.ImageFolder(DATA_ROOT / "train", transform=None)
    classes = full_train_plain.classes
    (SAVE_DIR / "classes.json").write_text(json.dumps(classes))
    print("Classes:", classes)

    n_total = len(full_train_plain.samples)
    n_val = int(n_total * VAL_FRAC)
    n_train = n_total - n_val
    g = torch.Generator().manual_seed(SEED)
    train_idx, val_idx = random_split(range(n_total), [n_train, n_val], generator=g)
    # Apply transforms after splitting (to avoid leakage)
    train_ds = Subset(datasets.ImageFolder(DATA_ROOT / "train", transform=train_t),
                      train_idx.indices if hasattr(train_idx, 'indices') else list(train_idx))
    val_ds   = Subset(datasets.ImageFolder(DATA_ROOT / "train", transform=eval_t),
                      val_idx.indices   if hasattr(val_idx, 'indices')   else list(val_idx))

    test_ds  = datasets.ImageFolder(DATA_ROOT / "test", transform=eval_t)

    # Class weights from the full train distribution
    weights, counts = compute_class_weights(datasets.ImageFolder(DATA_ROOT / "train"))
    print("Train counts (by class index):", counts)

    # Windows-safe workers
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_dl   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_dl  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # Build model
    model = build_model(num_classes=len(classes)).to(DEVICE)

    # ---- Phase 1: freeze backbone (features) & train head only
    if hasattr(model, "features"):
        for p in model.features.parameters():
            p.requires_grad = False
    else:
        # Fallback for architectures without .features attr
        for name, p in model.named_parameters():
            if "classifier" not in name and "fc" not in name:
                p.requires_grad = False

    criterion = nn.CrossEntropyLoss(weight=weights.to(DEVICE), label_smoothing=0.05)
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LR_HEAD)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=2, factor=0.5)

    best_acc, best_path = 0.0, SAVE_DIR / "best_model.pt"

    for epoch in range(1, EPOCHS+1):
        # ---- Unfreeze after FREEZE_EPOCHS
        if epoch == FREEZE_EPOCHS + 1:
            if hasattr(model, "features"):
                for p in model.features.parameters():
                    p.requires_grad = True
            else:
                for p in model.parameters():
                    p.requires_grad = True
            optimizer = optim.AdamW(model.parameters(), lr=LR_FULL)
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=2, factor=0.5)
            print(f"[Info] Unfroze backbone at epoch {epoch}, LR set to {LR_FULL}")

        # ---- Train
        model.train()
        total, correct, loss_sum = 0, 0, 0.0
        for x,y in train_dl:
            x,y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * x.size(0)
            correct  += (logits.argmax(1) == y).sum().item()
            total    += x.size(0)
        train_acc = correct/max(1,total)

        # ---- Validate
        val_acc, val_loss = evaluate(model, val_dl, criterion)
        scheduler.step(val_loss)
        print(f"Epoch {epoch:02d} | train_acc={train_acc:.3f} val_acc={val_acc:.3f} val_loss={val_loss:.3f}")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({"model": model.state_dict(),
                        "classes": classes,
                        "name": MODEL_NAME}, best_path)

    # ---- Final Test
    ckpt = torch.load(best_path, map_location=DEVICE)
    model = build_model(num_classes=len(classes)).to(DEVICE)
    model.load_state_dict(ckpt["model"])
    model.eval()

    y_true, y_pred = [], []
    with torch.no_grad():
        for x,y in test_dl:
            x = x.to(DEVICE)
            logits = model(x)
            preds = logits.argmax(1).cpu().tolist()
            y_pred += preds
            y_true += y.tolist()

    print("\nClassification report:")
    rep_str = classification_report(y_true, y_pred, target_names=classes)
    print(rep_str)
    cm = confusion_matrix(y_true, y_pred)
    print("Confusion matrix:")
    print(cm)

    # Save metrics to files
    report_dict = classification_report(y_true, y_pred, target_names=classes, output_dict=True)
    (SAVE_DIR / "metrics.json").write_text(json.dumps(report_dict, indent=2))
    np.savetxt(SAVE_DIR / "confusion_matrix.csv", cm, fmt="%d", delimiter=",")

if __name__ == "__main__":
    main()
