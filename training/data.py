"""Paired images and masks for joint expert and router training."""

from itertools import count
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from asquareedit.images import _pad, prepare_inputs


PARTS = ("ref_image", "ref_mask", "tar_image", "tar_mask")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def _image_index(directory):
    if not directory.is_dir():
        raise FileNotFoundError(f"Missing sample directory: {directory}")
    names, stems = {}, {}
    for path in directory.rglob("*"):
        if path.suffix.lower() in IMAGE_SUFFIXES and path.is_file():
            name = path.relative_to(directory)
            names[name] = path
            stems.setdefault(name.with_suffix(""), []).append(path)
    return names, stems


def _resolve_image(index, name, directory):
    names, stems = index
    if name in names:
        return names[name]
    matches = stems.get(name.with_suffix(""), [])
    if len(matches) == 1:
        return matches[0]
    raise ValueError(f"Expected one image for {name} in {directory}, found {len(matches)}")


class EditDataset(Dataset):
    """Match reference and target images and masks by their relative paths."""

    def __init__(self, sources, size):
        if size < 16 or size % 16:
            raise ValueError("Panel size must be a positive multiple of 16")
        self.size = size
        self.samples = []
        for source in sources:
            root = Path(source).expanduser()
            indices = [_image_index(root / part) for part in PARTS]
            for name in sorted(indices[1][0]):
                paths = tuple(_resolve_image(index, name, root / part)
                              for part, index in zip(PARTS, indices))
                self.samples.append(paths)
        if not self.samples:
            raise ValueError(f"No matching training samples in {sources}")

    def __len__(self):
        return len(self.samples)

    def filter_empty_masks(self, rank=0, world_size=1):
        """Scan each mask pair on one rank and install the same filtered index on every rank."""
        rejected = []
        for index in range(rank, len(self.samples), world_size):
            paths = self.samples[index]
            for mask_position in (1, 3):
                with Image.open(paths[mask_position]) as mask:
                    if mask.convert("L").getextrema()[1] <= 128:
                        rejected.append((index, mask_position))
                        break
        if world_size > 1:
            from accelerate.utils import gather_object
            rejected = gather_object(rejected)
        if not rejected:
            return []
        rejected.sort()
        rejected_masks = [self.samples[i][part] for i, part in rejected]
        rejected_indices = {i for i, _ in rejected}
        self.samples = [sample for i, sample in enumerate(self.samples) if i not in rejected_indices]
        if not self.samples:
            raise ValueError(f"Every training pair contains an empty mask, including {rejected_masks[0]}")
        return rejected_masks

    def __getitem__(self, index):
        paths = self.samples[index]
        edit = prepare_inputs(*paths, self.size)
        # Use the inference crop, but start annealing with the unmodified ground-truth mask.
        y1, y2, x1, x2 = edit.box
        with Image.open(paths[3]) as image:
            mask = (np.array(image.convert("L")) > 128).astype(np.uint8)[y1:y2, x1:x2]
        side = max(mask.shape)
        square = _pad(mask, side, side, 0)
        if self.size < side:
            # Retain tiny foreground objects when downsampling.
            panel = cv2.resize(square.astype(np.float32), (self.size, self.size), interpolation=cv2.INTER_AREA) > 0
        else:
            panel = cv2.resize(square, (self.size, self.size), interpolation=cv2.INTER_NEAREST)
        return {
            "reference": torch.from_numpy(np.array(edit.reference)),
            "mask": torch.from_numpy(panel.astype(np.uint8)),
            "canvas": torch.from_numpy(np.array(edit.canvas)).permute(2, 0, 1),
        }


def training_batches(dataset, batch_size, workers, seed, rank, world_size):
    """Shuffle the pairs each epoch and yield one shard per training process."""
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, seed=seed)
    loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler, num_workers=workers)
    for epoch in count():
        sampler.set_epoch(epoch)
        yield from loader


def annealed_mask_mode(step, steps):
    rough_start = max(1, steps // 2)
    box_start = max(rough_start + 1, 3 * steps // 4)
    if step < rough_start:
        return "fine"
    return "rough" if step < box_start else "box"


def _perlin(points, gradients):
    """Sample a 2D gradient-noise lattice at (x, y) contour points."""
    cells = np.floor(points).astype(np.int32)
    fraction = points - cells
    fade = fraction**3 * (fraction * (fraction * 6 - 15) + 10)
    values = np.zeros(len(points))
    for dy in (0, 1):
        wy = fade[:, 1] if dy else 1 - fade[:, 1]
        for dx in (0, 1):
            wx = fade[:, 0] if dx else 1 - fade[:, 0]
            gradient = gradients[cells[:, 1] + dy, cells[:, 0] + dx]
            values += wx * wy * (gradient * (fraction - (dx, dy))).sum(axis=1)
    return values


def _rough_mask(panel):
    height, width = panel.shape
    side = min(height, width)
    radius = max(1, side // 96)
    diameter = 2 * radius + 1
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
    dilated = cv2.dilate(panel, disk)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError("Empty foreground in training crop")
    spacing = max(4, side // 12)
    # Extra cells allow the y displacement to sample an offset noise field.
    angles = np.random.uniform(0, 2 * np.pi, (height // spacing + 7, width // spacing + 7))
    gradients = np.stack((np.cos(angles), np.sin(angles)), axis=-1)
    origin = np.random.random(2)
    xy = np.concatenate(contours)[:, 0]
    points = xy / spacing + origin
    noise = np.column_stack((_perlin(points, gradients), _perlin(points + 3.5, gradients)))
    perturbed = np.rint(xy + 2 * radius * noise)
    perturbed = np.clip(perturbed, (0, 0), (width - 1, height - 1)).astype(np.int32)
    rough = panel.copy()
    ends = np.cumsum([len(contour) for contour in contours])
    for contour in np.split(perturbed, ends[:-1]):
        cv2.fillPoly(rough, [contour], color=1)
    return rough


def canvas_mask(panels, mode, step, steps):
    """Return Bx1xHx2W masks with the reference half protected."""
    if mode == "anneal":
        mode = annealed_mask_mode(step, steps)
    if mode == "fine":
        right = panels.unsqueeze(1).float()
    else:
        masks = []
        for panel in panels.detach().to(device="cpu", dtype=torch.uint8).numpy():
            mask = _rough_mask(panel)
            if mode == "box":
                x, y, width, height = cv2.boundingRect(mask)
                mask.fill(0)
                mask[y:y + height, x:x + width] = 1
            masks.append(mask)
        right = torch.from_numpy(np.stack(masks)).to(device=panels.device, dtype=torch.float32).unsqueeze(1)
    return torch.cat((torch.zeros_like(right), right), dim=-1)
