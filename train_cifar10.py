import os
import csv
import time
import argparse

import torch
import torch.nn as nn

from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.models import vit_b_16, ViT_B_16_Weights


# ============================================================
# 1. 命令行参数
# ============================================================

def get_args():
    parser = argparse.ArgumentParser(
        description="Fine-tune ViT-B/16 on CIFAR-10"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="Number of training epochs"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size"
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=3e-5,
        help="Learning rate"
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of DataLoader workers"
    )

    parser.add_argument(
        "--val-size",
        type=int,
        default=5000,
        help="Number of validation samples"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed"
    )

    parser.add_argument(
        "--out",
        type=str,
        default="runs/cifar10_vitb16_amp",
        help="Output directory"
    )

    return parser.parse_args()


# ============================================================
# 2. Validation / Test
# ============================================================

def evaluate(
    model,
    loader,
    criterion,
    device,
    amp_enabled
):

    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(
                device,
                non_blocking=True
            )

            labels = labels.to(
                device,
                non_blocking=True
            )

            # AMP 前向传播
            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp_enabled
            ):

                outputs = model(images)

                loss = criterion(
                    outputs,
                    labels
                )

            total_loss += (
                loss.item()
                * images.size(0)
            )

            predictions = outputs.argmax(
                dim=1
            )

            total_correct += (
                predictions == labels
            ).sum().item()

            total_samples += labels.size(0)

    avg_loss = (
        total_loss
        / total_samples
    )

    accuracy = (
        100.0
        * total_correct
        / total_samples
    )

    return avg_loss, accuracy


# ============================================================
# 3. 主程序
# ============================================================

def main():

    args = get_args()


    # --------------------------------------------------------
    # 3.1 固定随机种子
    # --------------------------------------------------------

    torch.manual_seed(args.seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(
            args.seed
        )


    # --------------------------------------------------------
    # 3.2 选择计算设备
    # --------------------------------------------------------

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)


    # --------------------------------------------------------
    # 3.3 CUDA 优化
    # --------------------------------------------------------

    if device.type == "cuda":

        torch.backends.cudnn.benchmark = True


    # --------------------------------------------------------
    # 3.4 AMP
    # --------------------------------------------------------

    amp_enabled = (
        device.type == "cuda"
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=amp_enabled
    )

    print(
        "AMP enabled:",
        amp_enabled
    )


    # --------------------------------------------------------
    # 3.5 创建输出目录
    # --------------------------------------------------------

    os.makedirs(
        args.out,
        exist_ok=True
    )


    # ========================================================
    # 4. 数据预处理
    # ========================================================

    # --------------------------------------------------------
    # 4.1 Train
    # --------------------------------------------------------

    train_transform = transforms.Compose([

        transforms.Resize(
            (224, 224)
        ),

        transforms.RandomHorizontalFlip(),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[
                0.485,
                0.456,
                0.406
            ],
            std=[
                0.229,
                0.224,
                0.225
            ]
        )
    ])


    # --------------------------------------------------------
    # 4.2 Validation / Test
    # --------------------------------------------------------

    eval_transform = transforms.Compose([

        transforms.Resize(
            (224, 224)
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[
                0.485,
                0.456,
                0.406
            ],
            std=[
                0.229,
                0.224,
                0.225
            ]
        )
    ])


    # ========================================================
    # 5. CIFAR-10
    # ========================================================

    # 复用之前 ResNet 已下载的数据
    data_root = (
        "data"
    )


    # --------------------------------------------------------
    # 5.1 用于 Train 的 CIFAR-10
    # --------------------------------------------------------

    full_train_dataset = datasets.CIFAR10(
        root=data_root,
        train=True,
        download=True,
        transform=train_transform
    )


    # --------------------------------------------------------
    # 5.2 用于 Validation 的 CIFAR-10
    #
    # 与 full_train_dataset 是相同的 50000 张图，
    # 但不使用 RandomHorizontalFlip
    # --------------------------------------------------------

    full_val_dataset = datasets.CIFAR10(
        root=data_root,
        train=True,
        download=True,
        transform=eval_transform
    )


    # --------------------------------------------------------
    # 5.3 官方 Test Set
    # --------------------------------------------------------

    test_dataset = datasets.CIFAR10(
        root=data_root,
        train=False,
        download=True,
        transform=eval_transform
    )


    # ========================================================
    # 6. Train / Validation 划分
    # ========================================================

    total_train_size = len(
        full_train_dataset
    )

    val_size = args.val_size

    train_size = (
        total_train_size
        - val_size
    )


    # 固定 seed，保证每次划分完全一致

    generator = (
        torch.Generator()
        .manual_seed(args.seed)
    )


    indices = torch.randperm(
        total_train_size,
        generator=generator
    ).tolist()


    train_indices = indices[
        :train_size
    ]

    val_indices = indices[
        train_size:
    ]


    train_dataset = Subset(
        full_train_dataset,
        train_indices
    )

    val_dataset = Subset(
        full_val_dataset,
        val_indices
    )


    # ========================================================
    # 7. DataLoader
    # ========================================================

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True
    )


    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True
    )


    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True
    )


    print(
        "Train samples:",
        len(train_dataset)
    )

    print(
        "Validation samples:",
        len(val_dataset)
    )

    print(
        "Test samples:",
        len(test_dataset)
    )

    print(
        "Train batches:",
        len(train_loader)
    )

    print(
        "Validation batches:",
        len(val_loader)
    )

    print(
        "Test batches:",
        len(test_loader)
    )


    # ========================================================
    # 8. ViT-B/16
    # ========================================================

    # --------------------------------------------------------
    # 8.1 ImageNet 预训练权重
    # --------------------------------------------------------

    weights = (
        ViT_B_16_Weights
        .IMAGENET1K_V1
    )


    # --------------------------------------------------------
    # 8.2 创建 ViT-B/16
    # --------------------------------------------------------

    model = vit_b_16(
        weights=weights
    )


    # --------------------------------------------------------
    # 8.3 原始分类头：
    #
    # 768 -> 1000
    # --------------------------------------------------------

    in_features = (
        model
        .heads
        .head
        .in_features
    )


    # --------------------------------------------------------
    # 8.4 CIFAR-10 分类头：
    #
    # 768 -> 10
    # --------------------------------------------------------

    model.heads.head = nn.Linear(
        in_features,
        10
    )


    # --------------------------------------------------------
    # 8.5 移动到 GPU
    # --------------------------------------------------------

    model = model.to(device)


    print(
        "Classifier:",
        model.heads
    )


    # ========================================================
    # 9. Loss
    # ========================================================

    criterion = (
        nn.CrossEntropyLoss()
    )


    # ========================================================
    # 10. Optimizer
    #
    # model.parameters() 表示整个 ViT 都参与训练：
    #
    # Patch Embedding
    # Position Embedding
    # CLS
    # Transformer × 12
    # Q / K / V
    # MLP
    # LayerNorm
    # Classification Head
    #
    # 因此这里是 Full Fine-tuning
    # ========================================================

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=0.01
    )


    # ========================================================
    # 11. CSV 日志
    # ========================================================

    log_path = os.path.join(
        args.out,
        "training_log.csv"
    )


    with open(
        log_path,
        "w",
        newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "epoch",
            "train_loss",
            "train_acc",
            "val_loss",
            "val_acc"
        ])


    # ========================================================
    # 12. Best checkpoint
    # ========================================================

    best_val_acc = 0.0


    best_model_path = os.path.join(
        args.out,
        "best.pt"
    )


    # ========================================================
    # 13. Training Time / Peak GPU Memory
    #
    # 计时从正式训练开始前启动，
    # 因此不包含：
    #
    # 数据集加载
    # 模型创建
    # ImageNet 预训练权重加载
    #
    # 但包含：
    #
    # 10 个 epoch 的训练
    # 每个 epoch 后的 Validation
    # ========================================================

    if device.type == "cuda":

        # 清理未使用缓存
        torch.cuda.empty_cache()

        # 将峰值显存统计从这里重新开始
        torch.cuda.reset_peak_memory_stats(
            device
        )

        # CUDA 是异步执行的，
        # 开始计时前等待已有 GPU 操作完成
        torch.cuda.synchronize()


    training_start_time = (
        time.perf_counter()
    )


    # ========================================================
    # 14. Training
    # ========================================================

    for epoch in range(
        args.epochs
    ):

        # ====================================================
        # 14.1 Train
        # ====================================================

        model.train()

        train_loss = 0.0
        train_correct = 0
        train_total = 0


        for batch_idx, (
            images,
            labels
        ) in enumerate(
            train_loader
        ):

            # ----------------------------------------------
            # 数据送入 GPU
            # ----------------------------------------------

            images = images.to(
                device,
                non_blocking=True
            )

            labels = labels.to(
                device,
                non_blocking=True
            )


            # ----------------------------------------------
            # 清空上一 batch 梯度
            # ----------------------------------------------

            optimizer.zero_grad(
                set_to_none=True
            )


            # ----------------------------------------------
            # AMP Forward
            # ----------------------------------------------

            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp_enabled
            ):

                outputs = model(images)

                loss = criterion(
                    outputs,
                    labels
                )


            # ----------------------------------------------
            # AMP Backward
            # ----------------------------------------------

            scaler.scale(
                loss
            ).backward()


            # ----------------------------------------------
            # 更新参数
            # ----------------------------------------------

            scaler.step(
                optimizer
            )


            # ----------------------------------------------
            # 更新 GradScaler
            # ----------------------------------------------

            scaler.update()


            # ----------------------------------------------
            # 统计 Train Loss
            # ----------------------------------------------

            train_loss += (
                loss.item()
                * images.size(0)
            )


            # ----------------------------------------------
            # 计算预测类别
            # ----------------------------------------------

            predictions = outputs.argmax(
                dim=1
            )


            # ----------------------------------------------
            # 统计正确样本数
            # ----------------------------------------------

            train_correct += (
                predictions == labels
            ).sum().item()


            train_total += (
                labels.size(0)
            )


            # ----------------------------------------------
            # 每 100 个 batch 显示一次进度
            # ----------------------------------------------

            if (
                batch_idx + 1
            ) % 100 == 0:

                current_acc = (
                    100.0
                    * train_correct
                    / train_total
                )

                print(
                    f"Epoch "
                    f"[{epoch + 1}/{args.epochs}] "
                    f"Batch "
                    f"[{batch_idx + 1}/"
                    f"{len(train_loader)}] "
                    f"Loss: "
                    f"{loss.item():.4f} "
                    f"Acc: "
                    f"{current_acc:.2f}%"
                )


        # ====================================================
        # 14.2 Epoch Train Result
        # ====================================================

        train_loss = (
            train_loss
            / train_total
        )

        train_acc = (
            100.0
            * train_correct
            / train_total
        )


        # ====================================================
        # 14.3 Validation
        # ====================================================

        val_loss, val_acc = evaluate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            amp_enabled=amp_enabled
        )


        print(
            f"\nEpoch "
            f"[{epoch + 1}/{args.epochs}] "
            f"Train Loss: "
            f"{train_loss:.4f} "
            f"Train Acc: "
            f"{train_acc:.2f}% "
            f"Val Loss: "
            f"{val_loss:.4f} "
            f"Val Acc: "
            f"{val_acc:.2f}%"
        )


        # ====================================================
        # 14.4 保存 CSV
        # ====================================================

        with open(
            log_path,
            "a",
            newline=""
        ) as f:

            writer = csv.writer(f)

            writer.writerow([
                epoch + 1,
                train_loss,
                train_acc,
                val_loss,
                val_acc
            ])


        # ====================================================
        # 14.5 保存最佳 Validation 模型
        # ====================================================

        if val_acc > best_val_acc:

            best_val_acc = val_acc

            torch.save(
                model.state_dict(),
                best_model_path
            )

            print(
                "Saved best model:",
                best_model_path
            )


        print()


    # ========================================================
    # 15. Training Time / Peak GPU Memory Result
    # ========================================================

    if device.type == "cuda":

        # 停止计时前等待所有 GPU 操作真正执行完成
        torch.cuda.synchronize()


    training_seconds = (
        time.perf_counter()
        - training_start_time
    )


    if device.type == "cuda":

        peak_gpu_memory_mb = (
            torch.cuda.max_memory_allocated(
                device
            )
            / (1024 ** 2)
        )

    else:

        peak_gpu_memory_mb = 0.0


    # ========================================================
    # 16. Training finished
    # ========================================================

    print(
        "Training finished."
    )

    print(
        f"Best Validation Acc: "
        f"{best_val_acc:.2f}%"
    )

    print(
        f"Training Time: "
        f"{training_seconds:.2f} s"
    )

    if device.type == "cuda":

        print(
            f"Peak GPU Memory: "
            f"{peak_gpu_memory_mb:.2f} MB"
        )


    # ========================================================
    # 17. Load best.pt
    # ========================================================

    print(
        "\nLoading best model..."
    )


    state_dict = torch.load(
        best_model_path,
        map_location=device,
        weights_only=True
    )


    model.load_state_dict(
        state_dict
    )


    # ========================================================
    # 18. Final Test
    # ========================================================

    test_loss, test_acc = evaluate(
        model=model,
        loader=test_loader,
        criterion=criterion,
        device=device,
        amp_enabled=amp_enabled
    )


    # ========================================================
    # 19. 最终结果
    # ========================================================

    print(
        "\n=================================="
    )

    print(
        "Final Test Result"
    )

    print(
        "=================================="
    )

    print(
        f"Test Loss: "
        f"{test_loss:.4f}"
    )

    print(
        f"Test Accuracy: "
        f"{test_acc:.2f}%"
    )

    print(
        f"Best Validation Accuracy: "
        f"{best_val_acc:.2f}%"
    )

    print(
        f"Training Time: "
        f"{training_seconds:.2f} s"
    )

    if device.type == "cuda":

        print(
            f"Peak GPU Memory: "
            f"{peak_gpu_memory_mb:.2f} MB"
        )

    print(
        "Best model:",
        best_model_path
    )

    print(
        "Training log:",
        log_path
    )

    print(
        "=================================="
    )


    test_result_path = os.path.join(
        args.out,
        "test_result.txt"
    )


    with open(
        test_result_path,
        "w"
    ) as f:

        f.write(
            f"Best Validation Accuracy: "
            f"{best_val_acc:.2f}%\n"
        )

        f.write(
            f"Test Loss: "
            f"{test_loss:.4f}\n"
        )

        f.write(
            f"Test Accuracy: "
            f"{test_acc:.2f}%\n"
        )

        f.write(
            f"Training Time: "
            f"{training_seconds:.2f} s\n"
        )

        f.write(
            f"Peak GPU Memory: "
            f"{peak_gpu_memory_mb:.2f} MB\n"
        )


    print(
        "Test result:",
        test_result_path
    )


# ============================================================
# 20. 程序入口
# ============================================================

if __name__ == "__main__":
    main()