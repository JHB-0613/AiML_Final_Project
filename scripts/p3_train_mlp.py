
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import json

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001
# 앙상블: 같은 데이터로 seed만 바꿔 모델 5개를 학습 → p4에서 확률을 평균
# (seed 하나만 쓰면 테스트 결과가 seed 운에 따라 흔들렸음, results/exp13_more_thanks 참고)
SEEDS = [42, 0, 1, 2, 3]

# TODO (Optional):
# Design a domain-specific model for your motion classification task.
class ActionMLP(nn.Module):
    def __init__(self, input_size=30 * 99, num_classes=2):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)


def train_one(seed, X_train, y_train, X_val, y_val, num_classes, device):
    """seed 하나로 모델 1개를 학습하고, 검증 정확도가 가장 높았던 epoch의 가중치를 저장"""
    torch.manual_seed(seed)

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long)
    )
    val_dataset = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long)
    )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE
    )

    # Create MLP model
    model = ActionMLP(
        input_size=X_train.shape[1] * X_train.shape[2],   # 30 × 68 = 2040
        num_classes=num_classes
    ).to(device)

    counts = np.bincount(y_train, minlength=num_classes)
    class_weights = len(y_train) / (num_classes * counts)
    print("Class weights:", np.round(class_weights, 2))

    criterion = nn.CrossEntropyLoss(                          # 학습용: 적은 클래스 오답에 벌점 더 크게
        weight=torch.tensor(class_weights, dtype=torch.float32).to(device)
    )
    val_criterion = nn.CrossEntropyLoss()                     # 검증용
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_acc = -1.0

    for epoch in range(EPOCHS):

        # Training
        model.train()
        train_loss = 0.0
        train_correct = 0

        for X, y in train_loader:
            X, y = X.to(device), y.to(device)

            optimizer.zero_grad()

            logits = model(X)
            loss = criterion(logits, y)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(y)
            train_correct += (
                logits.argmax(dim=1) == y
            ).sum().item()

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0

        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)

                logits = model(X)
                loss = val_criterion(logits, y)

                val_loss += loss.item() * len(y)
                val_correct += (
                    logits.argmax(dim=1) == y
                ).sum().item()

        train_loss /= len(train_dataset)
        val_loss /= len(val_dataset)

        train_acc = train_correct / len(train_dataset)
        val_acc = val_correct / len(val_dataset)

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.3f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.3f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc

            torch.save(
                model.state_dict(),
                MODEL_DIR / f"best_mlp_seed{seed}.pth"
            )

    return best_val_acc


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)

    # Load dataset
    X_train = np.load(DATA_DIR / "X_train.npy")
    y_train = np.load(DATA_DIR / "y_train.npy")
    X_val = np.load(DATA_DIR / "X_val.npy")
    y_val = np.load(DATA_DIR / "y_val.npy")

    with open(DATA_DIR / "labels.json", encoding="utf-8") as f:
        labels = json.load(f)

    best = {}
    for seed in SEEDS:
        print(f"\n===== Seed {seed} =====")
        best[seed] = train_one(seed, X_train, y_train, X_val, y_val, len(labels), device)

    print("\nTraining completed.")
    for seed, acc in best.items():
        print(f"Seed {seed:>2}: best validation accuracy {acc:.3f}  -> checkpoints/best_mlp_seed{seed}.pth")
    print(f"Mean of {len(SEEDS)} models: {np.mean(list(best.values())):.3f}")


if __name__ == "__main__":
    main()
