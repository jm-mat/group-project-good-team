"""Fold BatchNorm and prepare the trained CNN for FPGA export."""

from copy import deepcopy
from pathlib import Path

import torch
import torch.nn as nn

from train_cnn_zybo import FallCNN


SOFTWARE_DIR = Path(__file__).resolve().parent
MODEL_DIR = SOFTWARE_DIR / "models"
TRAINED_MODEL_PATH = MODEL_DIR / "best_fall_cnn.pt"
FUSED_MODEL_PATH = MODEL_DIR / "fall_cnn_fused.pt"


def fuse_conv_batchnorm(conv, batchnorm):
    """Fold one BatchNorm layer into its preceding convolution."""
    if conv.bias is None:
        conv_bias = torch.zeros(conv.weight.size(0))
    else:
        conv_bias = conv.bias.detach().clone()

    weight = conv.weight.detach().clone()
    scale = batchnorm.weight.detach() / torch.sqrt(
        batchnorm.running_var.detach() + batchnorm.eps
    )

    fused_weight = weight * scale.reshape(-1, 1, 1, 1)
    fused_bias = batchnorm.bias.detach() + (
        conv_bias - batchnorm.running_mean.detach()
    ) * scale

    conv.weight = nn.Parameter(fused_weight)
    conv.bias = nn.Parameter(fused_bias)


def fuse_model(model):
    """Fold all Conv2d-BatchNorm pairs in FallCNN."""
    model = deepcopy(model)

    fuse_conv_batchnorm(model.stem[0], model.stem[1])
    model.stem[1] = nn.Identity()

    for block in [
        model.block1,
        model.block2,
        model.block3,
        model.block4,
        model.block5,
    ]:
        fuse_conv_batchnorm(block.conv1, block.bn1)
        fuse_conv_batchnorm(block.conv2, block.bn2)
        block.bn1 = nn.Identity()
        block.bn2 = nn.Identity()

        if isinstance(block.shortcut, nn.Sequential):
            fuse_conv_batchnorm(block.shortcut[0], block.shortcut[1])
            block.shortcut[1] = nn.Identity()

    model.eval()
    return model


def main():
    if not TRAINED_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Missing trained model:\n{TRAINED_MODEL_PATH}\n"
            "Run train_cnn.py first."
        )

    checkpoint = torch.load(TRAINED_MODEL_PATH, map_location="cpu")
    class_names = checkpoint.get(
        "class_names", ["irrelevant", "safe", "unsafe"]
    )

    model = FallCNN(num_classes=len(class_names))
    model.load_state_dict(checkpoint["model_state_dict"])
    fused_model = fuse_model(model)

    torch.save(
        {
            "model_state_dict": fused_model.state_dict(),
            "class_names": class_names,
            "class_to_idx": checkpoint.get("class_to_idx"),
            "image_size": checkpoint.get("image_size", 32),
            "mean": checkpoint.get("mean", (0.5,)),
            "std": checkpoint.get("std", (0.5,)),
            "model_name": "FallCNN_Fused",
        },
        FUSED_MODEL_PATH,
    )

    print("BatchNorm folding completed.")
    print(f"Saved fused model to:\n{FUSED_MODEL_PATH}")


if __name__ == "__main__":
    main()
