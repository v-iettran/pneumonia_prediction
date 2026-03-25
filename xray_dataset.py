"""Dataset for chest X-ray images loaded from ImageFolder-style (path, label) samples.

Defined in a real module so PyTorch DataLoader workers (spawn) can pickle/unpickle it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, List, Optional, Tuple, Union

from PIL import Image
from torch.utils.data import Dataset


class XRayDataset(Dataset):
    def __init__(
        self,
        samples: List[Tuple[Union[str, Path], int]],
        transform: Optional[Callable[[Image.Image], Any]] = None,
    ):
        self.samples = samples
        self.targets = [y for _, y in samples]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label
