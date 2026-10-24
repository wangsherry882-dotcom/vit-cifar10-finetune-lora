import csv
import os

import matplotlib.pyplot as plt


# ============================================================
# 1. 日志文件路径
# ============================================================

log_path = "runs/cifar10_vitb16_amp/training_log.csv"

output_dir = "runs/cifar10_vitb16_amp"


# ============================================================
# 2. 读取 CSV
# ============================================================

epochs = []
train_loss = []
train_acc = []
val_loss = []
val_acc = []


with open(log_path, "r", newline="") as f:

    reader = csv.DictReader(f)

    for row in reader:

        epochs.append(
            int(row["epoch"])
        )

        train_loss.append(
            float(row["train_loss"])
        )

        train_acc.append(
            float(row["train_acc"])
        )

        val_loss.append(
            float(row["val_loss"])
        )

        val_acc.append(
            float(row["val_acc"])
        )


# ============================================================
# 3. Loss 曲线
# ============================================================

plt.figure(figsize=(8, 5))

plt.plot(
    epochs,
    train_loss,
    marker="o",
    label="Train Loss"
)

plt.plot(
    epochs,
    val_loss,
    marker="o",
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.xticks(epochs)

plt.grid(
    True,
    alpha=0.3
)

plt.legend()

plt.tight_layout()

loss_path = os.path.join(
    output_dir,
    "loss_curve.png"
)

plt.savefig(
    loss_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 4. Accuracy 曲线
# ============================================================

plt.figure(figsize=(8, 5))

plt.plot(
    epochs,
    train_acc,
    marker="o",
    label="Train Accuracy"
)

plt.plot(
    epochs,
    val_acc,
    marker="o",
    label="Validation Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")

plt.xticks(epochs)

plt.grid(
    True,
    alpha=0.3
)

plt.legend()

plt.tight_layout()

acc_path = os.path.join(
    output_dir,
    "accuracy_curve.png"
)

plt.savefig(
    acc_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 5. 输出保存位置
# ============================================================

print("Loss curve saved to:")
print(loss_path)

print("\nAccuracy curve saved to:")
print(acc_path)
