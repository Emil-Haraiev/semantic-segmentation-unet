# utils.py

import os
from typing import Tuple

import torch
import torchvision
from torch.utils.data import DataLoader

from dataset import CarvanaDataset


def save_checkpoint(state: dict, filename: str = "my_checkpoint.pth.tar") -> None:

    print(f"=> Saving checkpoint to {filename}")
    torch.save(state, filename)


def load_checkpoint(checkpoint: dict, model: torch.nn.Module) -> None:

    print("=> Loading checkpoint")
    model.load_state_dict(checkpoint["state_dict"])


def get_loaders(
        train_dir: str,
        train_maskdir: str,
        val_dir: str,
        val_maskdir: str,
        batch_size: int,
        train_transform,
        val_transform,
        num_workers: int = 4,
        pin_memory: bool = True,
) -> Tuple[DataLoader, DataLoader]:


    train_ds = CarvanaDataset(
        image_dir=train_dir,
        mask_dir=train_maskdir,
        transform=train_transform,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        shuffle=True,
    )

    val_ds = CarvanaDataset(
        image_dir=val_dir,
        mask_dir=val_maskdir,
        transform=val_transform,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        shuffle=False,
    )

    return train_loader, val_loader


def check_accuracy(loader: DataLoader, model: torch.nn.Module, device: str = "cuda") -> None:

    num_correct = 0
    num_pixels = 0
    dice_score = 0.0

    model.eval()

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)

            y = y.to(device).unsqueeze(1).float()

            preds = torch.sigmoid(model(x))

            preds = (preds > 0.5).float()

            num_correct += (preds == y).sum().item()
            num_pixels += torch.numel(preds)

            intersection = (preds * y).sum()
            union = (preds + y).sum()
            dice_score += (2 * intersection) / (union + 1e-8)

    acc = num_correct / num_pixels * 100.0
    dice_avg = dice_score / len(loader)

    print(f"Got {num_correct}/{num_pixels} with acc {acc:.2f}%")
    print(f"Dice score: {dice_avg:.4f}")

    model.train()


def save_predictions_as_imgs(
        loader: DataLoader,
        model: torch.nn.Module,
        folder: str = "saved_images/",
        device: str = "cuda",
) -> None:

    os.makedirs(folder, exist_ok=True)

    model.eval()
    with torch.no_grad():
        for idx, (x, y) in enumerate(loader):
            x = x.to(device=device)
            preds = torch.sigmoid(model(x))
            preds = (preds > 0.5).float()


            torchvision.utils.save_image(
                preds, os.path.join(folder, f"pred_{idx}.png")
            )

            torchvision.utils.save_image(
                y.unsqueeze(1), os.path.join(folder, f"mask_{idx}.png")
            )

    model.train()
