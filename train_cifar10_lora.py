import os
import csv
import time
import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.models import vit_b_16, ViT_B_16_Weights


# ============================================================
# 1. 命令行参数
# ============================================================

def get_args():

    parser = argparse.ArgumentParser(
        description="LoRA fine-tune ViT-B/16 on CIFAR-10"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=10
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=64
    )

    # 第一次 LoRA 实验先与 Full Fine-tuning 保持一致
    parser.add_argument(
        "--lr",
        type=float,
        default=3e-5
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=4
    )

    parser.add_argument(
        "--val-size",
        type=int,
        default=5000
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--out",
        type=str,
        default="runs/cifar10_vitb16_lora_r8"
    )

    # --------------------------------------------------------
    # LoRA 超参数
    # --------------------------------------------------------

    parser.add_argument(
        "--lora-r",
        type=int,
        default=8
    )

    parser.add_argument(
        "--lora-alpha",
        type=float,
        default=16.0
    )

    parser.add_argument(
        "--lora-dropout",
        type=float,
        default=0.1
    )

    # 用少量样本检查代码能否正常运行
    parser.add_argument(
        "--smoke",
        action="store_true"
    )

    return parser.parse_args()


# ============================================================
# 2. Q + V LoRA MultiHeadAttention
# ============================================================

class LoRAMultiheadAttention(nn.Module):

    """
    TorchVision ViT 使用：

        in_proj_weight.shape = (2304, 768)

    其中：

        前 768 行       -> W_Q
        中间 768 行     -> W_K
        后 768 行       -> W_V

    本实验：

        W_Q' = W_Q + alpha/r * B_Q A_Q
        W_K' = W_K
        W_V' = W_V + alpha/r * B_V A_V

    原始 Q/K/V/O 全部冻结。

    只训练：

        Q-LoRA
        V-LoRA
    """

    def __init__(
        self,
        base_attn,
        r=8,
        alpha=16.0,
        lora_dropout=0.1
    ):

        super().__init__()

        if not base_attn.batch_first:

            raise ValueError(
                "This LoRA implementation requires batch_first=True."
            )

        if base_attn.in_proj_weight is None:

            raise ValueError(
                "Expected fused QKV in_proj_weight."
            )

        if r <= 0:

            raise ValueError(
                "LoRA rank r must be greater than 0."
            )

        # ----------------------------------------------------
        # 原始 MultiHeadAttention
        # ----------------------------------------------------

        self.base_attn = base_attn

        self.embed_dim = (
            base_attn.embed_dim
        )

        self.num_heads = (
            base_attn.num_heads
        )

        self.head_dim = (
            self.embed_dim
            // self.num_heads
        )

        # ----------------------------------------------------
        # LoRA 配置
        # ----------------------------------------------------

        self.r = r

        self.alpha = alpha

        self.scaling = (
            alpha / r
        )

        self.lora_dropout = nn.Dropout(
            lora_dropout
        )

        # ----------------------------------------------------
        # Q-LoRA
        #
        # 768 -> r -> 768
        # ----------------------------------------------------

        self.q_lora_A = nn.Linear(
            self.embed_dim,
            r,
            bias=False
        )

        self.q_lora_B = nn.Linear(
            r,
            self.embed_dim,
            bias=False
        )

        # ----------------------------------------------------
        # V-LoRA
        #
        # 768 -> r -> 768
        # ----------------------------------------------------

        self.v_lora_A = nn.Linear(
            self.embed_dim,
            r,
            bias=False
        )

        self.v_lora_B = nn.Linear(
            r,
            self.embed_dim,
            bias=False
        )

        # ----------------------------------------------------
        # LoRA 初始化
        #
        # A：随机初始化
        # B：初始化为 0
        #
        # 因此刚加入 LoRA 时：
        #
        # ΔW = 0
        #
        # 不会破坏原预训练模型
        # ----------------------------------------------------

        nn.init.kaiming_uniform_(
            self.q_lora_A.weight,
            a=5 ** 0.5
        )

        nn.init.zeros_(
            self.q_lora_B.weight
        )

        nn.init.kaiming_uniform_(
            self.v_lora_A.weight,
            a=5 ** 0.5
        )

        nn.init.zeros_(
            self.v_lora_B.weight
        )

        # ----------------------------------------------------
        # 冻结原始 Attention
        # ----------------------------------------------------

        for param in self.base_attn.parameters():

            param.requires_grad = False


    def forward(
        self,
        query,
        key,
        value,
        key_padding_mask=None,
        need_weights=True,
        attn_mask=None,
        average_attn_weights=True,
        is_causal=False
    ):

        # TorchVision ViT 中不使用这些 mask
        if key_padding_mask is not None:

            raise NotImplementedError(
                "key_padding_mask is not used "
                "by TorchVision ViT-B/16."
            )

        if attn_mask is not None:

            raise NotImplementedError(
                "attn_mask is not used "
                "by TorchVision ViT-B/16."
            )

        # ====================================================
        # 2.1 拆分 Q / K / V 原始权重
        # ====================================================

        w_q, w_k, w_v = (
            self.base_attn
            .in_proj_weight
            .chunk(
                3,
                dim=0
            )
        )

        if self.base_attn.in_proj_bias is not None:

            b_q, b_k, b_v = (
                self.base_attn
                .in_proj_bias
                .chunk(
                    3,
                    dim=0
                )
            )

        else:

            b_q = None
            b_k = None
            b_v = None


        # ====================================================
        # 2.2 Q
        #
        # 原始 Q
        # +
        # LoRA 修正
        # ====================================================

        q = F.linear(
            query,
            w_q,
            b_q
        )

        q_lora = self.q_lora_B(
            self.q_lora_A(
                self.lora_dropout(
                    query
                )
            )
        )

        q = (
            q
            +
            self.scaling
            * q_lora
        )


        # ====================================================
        # 2.3 K
        #
        # K 完全使用冻结的预训练参数
        # ====================================================

        k = F.linear(
            key,
            w_k,
            b_k
        )


        # ====================================================
        # 2.4 V
        #
        # 原始 V
        # +
        # LoRA 修正
        # ====================================================

        v = F.linear(
            value,
            w_v,
            b_v
        )

        v_lora = self.v_lora_B(
            self.v_lora_A(
                self.lora_dropout(
                    value
                )
            )
        )

        v = (
            v
            +
            self.scaling
            * v_lora
        )


        # ====================================================
        # 2.5 Multi-Head reshape
        #
        # [B, N, 768]
        #
        # ->
        #
        # [B, 12, N, 64]
        # ====================================================

        batch_size = q.size(0)

        q_len = q.size(1)
        k_len = k.size(1)
        v_len = v.size(1)

        q = q.reshape(
            batch_size,
            q_len,
            self.num_heads,
            self.head_dim
        ).transpose(
            1,
            2
        )

        k = k.reshape(
            batch_size,
            k_len,
            self.num_heads,
            self.head_dim
        ).transpose(
            1,
            2
        )

        v = v.reshape(
            batch_size,
            v_len,
            self.num_heads,
            self.head_dim
        ).transpose(
            1,
            2
        )


        # ====================================================
        # 2.6 Attention
        # ====================================================

        if self.training:

            attention_dropout = float(
                self.base_attn.dropout
            )

        else:

            attention_dropout = 0.0


        # TorchVision ViT 实际调用 need_weights=False
        if not need_weights:

            attn_output = (
                F.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    attn_mask=None,
                    dropout_p=attention_dropout,
                    is_causal=is_causal
                )
            )

            attn_weights = None


        else:

            scale = (
                self.head_dim
                ** -0.5
            )

            scores = torch.matmul(
                q,
                k.transpose(
                    -2,
                    -1
                )
            )

            scores = (
                scores
                * scale
            )

            attn_weights = torch.softmax(
                scores,
                dim=-1
            )

            attn_weights = F.dropout(
                attn_weights,
                p=attention_dropout,
                training=self.training
            )

            attn_output = torch.matmul(
                attn_weights,
                v
            )


        # ====================================================
        # 2.7 多头重新拼接
        #
        # [B, 12, N, 64]
        #
        # ->
        #
        # [B, N, 768]
        # ====================================================

        attn_output = (
            attn_output
            .transpose(
                1,
                2
            )
            .contiguous()
            .reshape(
                batch_size,
                q_len,
                self.embed_dim
            )
        )


        # ====================================================
        # 2.8 冻结的 Output Projection
        # ====================================================

        attn_output = (
            self.base_attn
            .out_proj(
                attn_output
            )
        )


        if need_weights:

            if average_attn_weights:

                attn_weights = (
                    attn_weights
                    .mean(
                        dim=1
                    )
                )

            return (
                attn_output,
                attn_weights
            )

        return (
            attn_output,
            None
        )


# ============================================================
# 3. 将 LoRA 加入 ViT
# ============================================================

def inject_lora_into_vit(
    model,
    r,
    alpha,
    lora_dropout
):

    # --------------------------------------------------------
    # 先冻结整个 ViT
    # --------------------------------------------------------

    for param in model.parameters():

        param.requires_grad = False


    replaced = 0


    # --------------------------------------------------------
    # 12 个 EncoderBlock
    # --------------------------------------------------------

    for layer in model.encoder.layers:

        original_attn = (
            layer.self_attention
        )

        layer.self_attention = (
            LoRAMultiheadAttention(
                base_attn=original_attn,
                r=r,
                alpha=alpha,
                lora_dropout=lora_dropout
            )
        )

        replaced += 1


    # --------------------------------------------------------
    # CIFAR-10 分类头必须参与训练
    # --------------------------------------------------------

    for param in (
        model
        .heads
        .head
        .parameters()
    ):

        param.requires_grad = True


    return replaced


# ============================================================
# 4. 参数统计
# ============================================================

def count_parameters(model):

    total_params = sum(
        param.numel()
        for param in model.parameters()
    )

    trainable_params = sum(
        param.numel()
        for param in model.parameters()
        if param.requires_grad
    )

    trainable_ratio = (
        100.0
        * trainable_params
        / total_params
    )

    return (
        total_params,
        trainable_params,
        trainable_ratio
    )


def print_trainable_parameters(
    model
):

    print(
        "\n===== Trainable Parameters ====="
    )

    for name, param in (
        model.named_parameters()
    ):

        if param.requires_grad:

            print(
                f"{name:90s} "
                f"{tuple(param.shape)}"
            )


# ============================================================
# 5. Validation / Test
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


            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp_enabled
            ):

                outputs = model(
                    images
                )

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
                predictions
                == labels
            ).sum().item()


            total_samples += (
                labels.size(0)
            )


    avg_loss = (
        total_loss
        / total_samples
    )


    accuracy = (
        100.0
        * total_correct
        / total_samples
    )


    return (
        avg_loss,
        accuracy
    )


# ============================================================
# 6. 主程序
# ============================================================

def main():

    args = get_args()


    # ========================================================
    # 6.1 随机种子
    # ========================================================

    torch.manual_seed(
        args.seed
    )

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(
            args.seed
        )


    # ========================================================
    # 6.2 GPU
    # ========================================================

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )


    print(
        "Device:",
        device
    )


    if device.type == "cuda":

        torch.backends.cudnn.benchmark = True


    # ========================================================
    # 6.3 AMP
    # ========================================================

    amp_enabled = (
        device.type
        == "cuda"
    )


    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=amp_enabled
    )


    print(
        "AMP enabled:",
        amp_enabled
    )


    # ========================================================
    # 6.4 输出目录
    # ========================================================

    os.makedirs(
        args.out,
        exist_ok=True
    )


    # ========================================================
    # 7. 数据预处理
    # ========================================================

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
    # 8. CIFAR-10
    # ========================================================

    data_root = (
        "data"
    )


    full_train_dataset = datasets.CIFAR10(

        root=data_root,

        train=True,

        download=True,

        transform=train_transform
    )


    full_val_dataset = datasets.CIFAR10(

        root=data_root,

        train=True,

        download=True,

        transform=eval_transform
    )


    test_dataset = datasets.CIFAR10(

        root=data_root,

        train=False,

        download=True,

        transform=eval_transform
    )


    # ========================================================
    # 9. Train / Validation 划分
    # ========================================================

    total_train_size = len(
        full_train_dataset
    )


    val_size = (
        args.val_size
    )


    train_size = (
        total_train_size
        - val_size
    )


    generator = (

        torch.Generator()

        .manual_seed(
            args.seed
        )
    )


    indices = torch.randperm(

        total_train_size,

        generator=generator

    ).tolist()


    train_indices = (
        indices[
            :train_size
        ]
    )


    val_indices = (
        indices[
            train_size:
        ]
    )


    # ========================================================
    # 9.1 Smoke Test
    # ========================================================

    if args.smoke:

        train_indices = (
            train_indices[:512]
        )

        val_indices = (
            val_indices[:256]
        )

        test_indices = list(
            range(
                min(
                    256,
                    len(test_dataset)
                )
            )
        )

        test_dataset = Subset(
            test_dataset,
            test_indices
        )


    train_dataset = Subset(
        full_train_dataset,
        train_indices
    )


    val_dataset = Subset(
        full_val_dataset,
        val_indices
    )


    # ========================================================
    # 10. DataLoader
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
    # 11. ViT-B/16
    # ========================================================

    weights = (
        ViT_B_16_Weights
        .IMAGENET1K_V1
    )


    model = vit_b_16(
        weights=weights
    )


    # --------------------------------------------------------
    # 原始分类头 768 -> 1000
    # --------------------------------------------------------

    in_features = (

        model
        .heads
        .head
        .in_features
    )


    # --------------------------------------------------------
    # CIFAR-10 分类头 768 -> 10
    # --------------------------------------------------------

    model.heads.head = nn.Linear(
        in_features,
        10
    )


    # ========================================================
    # 12. 注入 Q + V LoRA
    # ========================================================

    replaced = inject_lora_into_vit(

        model=model,

        r=args.lora_r,

        alpha=args.lora_alpha,

        lora_dropout=args.lora_dropout
    )


    model = model.to(
        device
    )


    # ========================================================
    # 13. LoRA 信息
    # ========================================================

    print(
        "\n===== LoRA Configuration ====="
    )

    print(
        "Target: Q + V"
    )

    print(
        "LoRA rank r:",
        args.lora_r
    )

    print(
        "LoRA alpha:",
        args.lora_alpha
    )

    print(
        "LoRA dropout:",
        args.lora_dropout
    )

    print(
        "LoRA scaling alpha/r:",
        args.lora_alpha
        / args.lora_r
    )

    print(
        "Replaced attention blocks:",
        replaced
    )

    print(
        "Classifier:",
        model.heads
    )


    # ========================================================
    # 14. 参数统计
    # ========================================================

    (
        total_params,
        trainable_params,
        trainable_ratio

    ) = count_parameters(
        model
    )


    print(
        "\n===== Parameter Statistics ====="
    )


    print(
        f"Total parameters: "
        f"{total_params:,}"
    )


    print(
        f"Trainable parameters: "
        f"{trainable_params:,}"
    )


    print(
        f"Trainable ratio: "
        f"{trainable_ratio:.4f}%"
    )


    print_trainable_parameters(
        model
    )


    # ========================================================
    # 15. Loss
    # ========================================================

    criterion = (
        nn.CrossEntropyLoss()
    )


    # ========================================================
    # 16. Optimizer
    #
    # 只优化：
    #
    # Q-LoRA
    # V-LoRA
    # CIFAR-10 Head
    # ========================================================

    optimizer = torch.optim.AdamW(

        (
            param

            for param in model.parameters()

            if param.requires_grad
        ),

        lr=args.lr,

        weight_decay=0.01
    )


    # ========================================================
    # 17. CSV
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

        writer = csv.writer(
            f
        )


        writer.writerow([

            "epoch",

            "train_loss",

            "train_acc",

            "val_loss",

            "val_acc"
        ])


    # ========================================================
    # 18. Best Checkpoint
    # ========================================================

    best_val_acc = -1.0


    best_model_path = os.path.join(

        args.out,

        "best.pt"
    )


    # ========================================================
    # 19. 时间与显存统计开始
    # ========================================================

    if device.type == "cuda":

        torch.cuda.empty_cache()

        torch.cuda.reset_peak_memory_stats(
            device
        )

        torch.cuda.synchronize()


    training_start_time = (
        time.perf_counter()
    )


    # ========================================================
    # 20. Training
    # ========================================================

    for epoch in range(
        args.epochs
    ):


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


            images = images.to(

                device,

                non_blocking=True
            )


            labels = labels.to(

                device,

                non_blocking=True
            )


            optimizer.zero_grad(
                set_to_none=True
            )


            # =================================================
            # AMP Forward
            # =================================================

            with torch.amp.autocast(

                device_type=device.type,

                dtype=torch.float16,

                enabled=amp_enabled

            ):


                outputs = model(
                    images
                )


                loss = criterion(

                    outputs,

                    labels
                )


            # =================================================
            # Backward
            # =================================================

            scaler.scale(
                loss
            ).backward()


            scaler.step(
                optimizer
            )


            scaler.update()


            # =================================================
            # Train statistics
            # =================================================

            train_loss += (

                loss.item()

                * images.size(0)
            )


            predictions = outputs.argmax(
                dim=1
            )


            train_correct += (

                predictions
                == labels

            ).sum().item()


            train_total += (

                labels.size(0)
            )


            # =================================================
            # Progress
            # =================================================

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


        # =====================================================
        # Epoch Train
        # =====================================================

        train_loss = (
            train_loss
            / train_total
        )


        train_acc = (

            100.0

            * train_correct

            / train_total
        )


        # =====================================================
        # Validation
        # =====================================================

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


        # =====================================================
        # CSV
        # =====================================================

        with open(

            log_path,

            "a",

            newline=""

        ) as f:


            writer = csv.writer(
                f
            )


            writer.writerow([

                epoch + 1,

                train_loss,

                train_acc,

                val_loss,

                val_acc
            ])


        # =====================================================
        # 保存最佳模型
        # =====================================================

        if val_acc > best_val_acc:


            best_val_acc = (
                val_acc
            )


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
    # 21. 时间与显存统计
    # ========================================================

    if device.type == "cuda":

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
    # 22. Training Finished
    # ========================================================

    print(
        "Training finished."
    )


    print(

        f"Best Validation Acc: "

        f"{best_val_acc:.2f}%"
    )


    print(

        f"Training time: "

        f"{training_seconds:.2f} s"
    )


    if device.type == "cuda":

        print(

            f"Peak GPU memory: "

            f"{peak_gpu_memory_mb:.2f} MB"
        )


    # ========================================================
    # 23. 加载最佳模型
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
    # 24. Final Test
    # ========================================================

    test_loss, test_acc = evaluate(

        model=model,

        loader=test_loader,

        criterion=criterion,

        device=device,

        amp_enabled=amp_enabled
    )


    # ========================================================
    # 25. Final Result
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

        f"Total parameters: "

        f"{total_params:,}"
    )


    print(

        f"Trainable parameters: "

        f"{trainable_params:,}"
    )


    print(

        f"Trainable ratio: "

        f"{trainable_ratio:.4f}%"
    )


    print(

        f"Training time: "

        f"{training_seconds:.2f} s"
    )


    if device.type == "cuda":

        print(

            f"Peak GPU memory: "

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


    # ========================================================
    # 26. 保存实验总结
    # ========================================================

    test_result_path = os.path.join(

        args.out,

        "test_result.txt"
    )


    with open(

        test_result_path,

        "w"

    ) as f:


        f.write(
            "Method: LoRA Q+V\n"
        )


        f.write(

            f"LoRA rank r: "

            f"{args.lora_r}\n"
        )


        f.write(

            f"LoRA alpha: "

            f"{args.lora_alpha}\n"
        )


        f.write(

            f"LoRA dropout: "

            f"{args.lora_dropout}\n"
        )


        f.write(

            f"Learning rate: "

            f"{args.lr}\n"
        )


        f.write(

            f"Total parameters: "

            f"{total_params}\n"
        )


        f.write(

            f"Trainable parameters: "

            f"{trainable_params}\n"
        )


        f.write(

            f"Trainable ratio: "

            f"{trainable_ratio:.6f}%\n"
        )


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

            f"Training time seconds: "

            f"{training_seconds:.2f}\n"
        )


        if device.type == "cuda":

            f.write(

                f"Peak GPU memory MB: "

                f"{peak_gpu_memory_mb:.2f}\n"
            )


    print(

        "Test result:",

        test_result_path
    )


# ============================================================
# 27. 程序入口
# ============================================================

if __name__ == "__main__":

    main()