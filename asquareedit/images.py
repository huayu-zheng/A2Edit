"""Prepare the reference and target images and paste the edited crop back into the target."""

from dataclasses import dataclass
import math

import cv2
import numpy as np
from PIL import Image


def _read_pair(image_path, mask_path):
    with Image.open(image_path) as img:
        image = np.array(img.convert("RGB"))
    with Image.open(mask_path) as img:
        mask = (np.array(img.convert("L")) > 128).astype(np.uint8)
    if mask.shape != image.shape[:2]:
        raise ValueError(f"{mask_path} and {image_path} must have the same dimensions.")
    if not mask.any():
        raise ValueError(f"{mask_path} has no white foreground pixels (value > 128).")
    return image, mask


def _bounds(mask):
    ys = np.flatnonzero(np.any(mask, axis=1))
    xs = np.flatnonzero(np.any(mask, axis=0))
    # End coordinates are exclusive in NumPy slices, including at the image edge.
    return int(ys[0]), int(ys[-1]) + 1, int(xs[0]), int(xs[-1]) + 1


def _expand(box, height, width):
    y1, y2, x1, x2 = box
    h, w = y2 - y1, x2 - x1
    fraction = h * w / (height * width)
    target_fraction = 0.1 + 1.5 * fraction if fraction < 0.6 else 1.0
    scale = math.sqrt(target_fraction / fraction)
    dy = math.ceil(h * (scale - 1) / 2)
    dx = math.ceil(w * (scale - 1) / 2)
    return max(0, y1 - dy), min(height, y2 + dy), max(0, x1 - dx), min(width, x2 + dx)


def _target_box(mask):
    h, w = mask.shape
    box = _expand(_bounds(mask), h, w)
    y1, y2, x1, x2 = _expand(box, h, w)
    delta = (y2 - y1) - (x2 - x1)
    if delta > 0:
        x1, x2 = max(0, x1 - delta // 2), min(w, x2 + (delta + 1) // 2)
    elif delta < 0:
        gap = -delta
        y1, y2 = max(0, y1 - gap // 2), min(h, y2 + (gap + 1) // 2)
    return y1, y2, x1, x2


def _pad(image, height, width, fill):
    h, w = image.shape[:2]
    top, left = (height - h) // 2, (width - w) // 2
    padding = [(top, height - h - top), (left, width - w - left)]
    if image.ndim == 3:
        padding.append((0, 0))
    return np.pad(image, padding, mode="constant", constant_values=fill)


@dataclass
class EditInputs:
    reference: Image.Image
    canvas: Image.Image
    mask: Image.Image
    target: np.ndarray
    box: tuple

    def restore(self, generated):
        y1, y2, x1, x2 = self.box
        h, w = y2 - y1, x2 - x1
        side = max(h, w)
        right = generated.crop((generated.width // 2, 0, generated.width, generated.height))
        square = cv2.resize(np.asarray(right), (side, side))
        top, left = (side - h) // 2, (side - w) // 2
        crop = square[top:top + h, left:left + w]
        # The original compositor preserves a two-pixel rim around the edit crop.
        margin = 2 if min(h, w) > 4 else 0
        result = self.target.copy()
        result[y1 + margin:y2 - margin, x1 + margin:x2 - margin] = crop[margin:h - margin, margin:w - margin]
        return Image.fromarray(result)


def prepare_inputs(reference, reference_mask, target, target_mask, size):
    ref, ref_mask = _read_pair(reference, reference_mask)
    src, mask = _read_pair(target, target_mask)
    y1, y2, x1, x2 = _bounds(ref_mask)
    ref = np.where(ref_mask[:, :, None], ref, np.uint8(255))[y1:y2, x1:x2]
    h, w = ref.shape[:2]
    ref = _pad(ref, int(1.3 * h), int(1.3 * w), 255)
    side = max(ref.shape[:2])
    ref = cv2.resize(_pad(ref, side, side, 255), (size, size))

    mask = cv2.dilate(mask, np.ones((7, 7), np.uint8), iterations=2)
    box = _target_box(mask)
    y1, y2, x1, x2 = box
    side = max(y2 - y1, x2 - x1)
    crop = cv2.resize(_pad(src[y1:y2, x1:x2], side, side, 255), (size, size))
    square_mask = _pad(mask[y1:y2, x1:x2], side, side, 0)
    mask = cv2.resize(square_mask, (size, size))
    if not mask.any():
        # Linear sampling can miss the entire edit when the target is very small.
        coverage = cv2.resize(square_mask.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)
        mask = (coverage > 0).astype(np.uint8)
    canvas = np.concatenate((ref, crop), axis=1)
    canvas_mask = np.concatenate((np.zeros_like(mask), mask * 255), axis=1)
    return EditInputs(Image.fromarray(ref), Image.fromarray(canvas), Image.fromarray(canvas_mask), src, box)
