"""Load paired DIV2K Track 1 x8 images: 0861x8.png -> 0861.png."""

from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_tensor

# DIV2K LR/HR pairs are matched by image ID
class DIV2KDataset(Dataset):
    def __init__(self, lr_dir, hr_dir):
        self.lr_dir = Path(lr_dir)
        self.hr_dir = Path(hr_dir)
        if not self.lr_dir.is_dir() or not self.hr_dir.is_dir():
            raise FileNotFoundError(
                f"Dataset directories not found: {self.lr_dir}, {self.hr_dir}"
            )

        lr_files = sorted(self.lr_dir.glob("*x8.png"))
        if not lr_files:
            raise FileNotFoundError(f"No *x8.png files found in {self.lr_dir}")

        self.pairs = []
        for lr_path in lr_files:
            image_id = lr_path.stem.removesuffix("x8")
            hr_path = self.hr_dir / f"{image_id}.png"
            if not hr_path.is_file():
                raise FileNotFoundError(f"Missing HR image for {lr_path}: {hr_path}")
            self.pairs.append((image_id, lr_path, hr_path))

    def __len__(self):
        return len(self.pairs)
    
    # returns (image_id, lr, hr): RGB tensor [3, H, W] with values in [0,1]
    def __getitem__(self, idx):
        image_id, lr_path, hr_path = self.pairs[idx]
        with Image.open(lr_path) as image:
            lr = to_tensor(image.convert("RGB"))
        with Image.open(hr_path) as image:
            hr = to_tensor(image.convert("RGB"))
        return image_id, lr, hr
