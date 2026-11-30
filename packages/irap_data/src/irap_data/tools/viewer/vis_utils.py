"""Visualization helpers of the dataset viewer app.

They need numpy, torch and OpenCV, which the `torch` extra provides.
"""

import typing as T

import cv2
import numpy as np
import torch

from irap_data.metadata import IGNORE_LABEL_INDEX
from irap_data.missing_frames import compute_frame_presence


# Palette with ~25 distinct colors for good contrast on dark/light backgrounds.
# Index 0 is gray (often represents 'None' or 'Unknown').
_CLASS_COLOR_PALETTE = (
    "#808080",  # 0: Gray (None/Unknown)
    "#E6194B",  # 1: Red
    "#3CB44B",  # 2: Green
    "#FFE119",  # 3: Yellow
    "#4363D8",  # 4: Blue
    "#F58231",  # 5: Orange
    "#911EB4",  # 6: Purple
    "#42D4F4",  # 7: Cyan
    "#F032E6",  # 8: Magenta
    "#BFEF45",  # 9: Lime
    "#FABED4",  # 10: Pink
    "#469990",  # 11: Teal
    "#DCBEFF",  # 12: Lavender
    "#9A6324",  # 13: Brown
    "#FFFAC8",  # 14: Beige
    "#800000",  # 15: Maroon
    "#AAFFC3",  # 16: Mint
    "#808000",  # 17: Olive
    "#FFD8B1",  # 18: Apricot
    "#000075",  # 19: Navy
    "#A9A9A9",  # 20: Dark Gray
    "#E6BEFF",  # 21: Light Purple
    "#AA6E28",  # 22: Tan
    "#00FA9A",  # 23: Spring Green
    "#FF6347",  # 24: Tomato
)


def get_index_color(idx: int) -> str:
    """Return the hex color code for a class index, gray for 0 and negative indices."""
    if idx <= 0:
        return _CLASS_COLOR_PALETTE[0]
    return _CLASS_COLOR_PALETTE[1 + (idx - 1) % (len(_CLASS_COLOR_PALETTE) - 1)]


def format_class_value(values: T.Sequence[str], class_idx: int) -> str:
    """Format a class as '<value> (<class_idx>)', with '(unlabeled)' as the value for
    `IGNORE_LABEL_INDEX`.

    Args:
        values: The values of the attribute, in class-index order.

    Raises:
        IndexError: For a class index outside `values`.
    """
    if class_idx == IGNORE_LABEL_INDEX:
        return f"(unlabeled) ({class_idx})"
    if not 0 <= class_idx < len(values):
        raise IndexError(f"Class index {class_idx} is not in [0, {len(values)}).")
    return f"{values[class_idx]} ({class_idx})"


def tensor_image_to_uint8_np(tensor: torch.Tensor) -> np.ndarray:
    """Convert a (C, H, W) or (S, C, H, W) float tensor in [0, 1] to a uint8 HWC / SHWC array.

    A missing frame (see `irap_data.missing_frames`) is drawn as a gray frame with a white cross.
    """
    t = tensor.detach().cpu()
    is_present = compute_frame_presence(t).reshape(-1).tolist()
    # Contiguous, so that the frames of the reshaped array are views that OpenCV can draw into.
    hwc = t.movedim(-3, -1).contiguous().numpy()
    images = (np.clip(np.nan_to_num(hwc), 0, 1) * 255).astype(np.uint8)
    for image, image_is_present in zip(images.reshape(-1, *images.shape[-3:]), is_present):
        if not image_is_present:
            _draw_missing_frame(image)
    return images


def _draw_missing_frame(image: np.ndarray) -> None:
    """Draw the placeholder of a missing frame into an HWC uint8 image, in place."""
    height, width = image.shape[:2]
    image[...] = 128
    thickness = max(1, width // 100)
    cv2.line(image, (0, 0), (width - 1, height - 1), (255, 255, 255), thickness)
    cv2.line(image, (width - 1, 0), (0, height - 1), (255, 255, 255), thickness)


def create_composite_view_strip(images: np.ndarray) -> np.ndarray | None:
    """Compose the first frame on top of a strip of the other frames, scaled to the width of the
    first.

    Args:
        images: (S, H, W, C) frames.

    Returns:
        The composite image, or None for no frames.
    """
    if len(images) == 0:
        return None

    main_img = images[0]
    if len(images) == 1:
        return main_img

    ctx_strip = np.concatenate(images[1:], axis=1)
    w_main = main_img.shape[1]
    h_ctx, w_ctx = ctx_strip.shape[:2]
    scale = w_main / w_ctx
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    ctx_resized = cv2.resize(ctx_strip, (w_main, int(h_ctx * scale)), interpolation=interp)
    return np.concatenate([main_img, ctx_resized], axis=0)
