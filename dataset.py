
import os
from typing import Optional, Callable

from PIL import Image
from torch.utils.data import Dataset
import numpy as np


class CarvanaDataset(Dataset):
    def __init__(
            self,
            image_dir: str,
            mask_dir: str,
            transform: Optional[Callable] = None,
    ) -> None:
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.images = sorted(
            [
                f
                for f in os.listdir(image_dir)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
            ]
        )

    def __len__(self) -> int:
        return len(self.images)

    def _get_mask_path(self, img_name: str) -> str:
        base = os.path.splitext(img_name)[0]
        candidates = [
            f"{base}_mask.gif",
            f"{base}_mask.png",
            f"{base}_mask.jpg",
            f"{base}.png",
            f"{base}.jpg",
        ]

        for cand in candidates:
            full = os.path.join(self.mask_dir, cand)
            if os.path.exists(full):
                return full

        raise FileNotFoundError(
            f"Mask for image '{img_name}' not found in '{self.mask_dir}'. "
            f"Tried: {', '.join(candidates)}"
        )

    def __getitem__(self, index: int):
        img_name = self.images[index]
        img_path = os.path.join(self.image_dir, img_name)
        mask_path = self._get_mask_path(img_name)
        image = np.array(Image.open(img_path).convert("RGB"), dtype=np.float32)
        mask = np.array(Image.open(mask_path).convert("L"), dtype=np.float32)

        if mask.max() > 1.0:
            mask = mask / 255.0

        if self.transform is not None:
            augmented = self.transform(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"]

        return image, mask
