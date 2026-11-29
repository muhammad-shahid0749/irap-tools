"""Color jitter for sequence-of-frames examples.

Expects ``rgb`` tensors in [0, 1] (normalization is handled by the input
adapter). Applies ``torchvision.transforms.ColorJitter`` frame-by-frame, with
independently sampled parameters per frame: ``ColorJitter`` draws fresh factors
on each call. This matches the original ``irap_gaim`` pipeline, which likewise
transforms each frame separately in ``ImageSequenceDataset._load_image_sequence``.
Missing frames (see ``missing_frames``) are left as they are.
"""

import torch
from torchvision.transforms import transforms as T_trans

from .missing_frames import compute_frame_presence


# Jitter presets (single source of truth)
JITTER_STANDARD = dict(brightness=0.6, contrast=0.3, saturation=0.2, hue=0.02)
JITTER_STRONG = dict(brightness=0.8, contrast=0.8, saturation=0.8, hue=0.2)


def make_sequence_color_jitter(
    *,
    brightness: float = None,
    contrast: float = None,
    saturation: float = None,
    hue: float = None,
    preset: dict = None,
):
    """Builds a callable that color-jitters the ``rgb`` field of an example.

    Args:
        brightness, contrast, saturation, hue: Individual parameters (override preset).
        preset: A dict with jitter parameters (e.g. JITTER_STANDARD, JITTER_STRONG).
                If None, uses JITTER_STANDARD.
    """
    if preset is None:
        preset = JITTER_STANDARD

    # Allow individual params to override preset
    params = dict(preset)
    if brightness is not None:
        params["brightness"] = brightness
    if contrast is not None:
        params["contrast"] = contrast
    if saturation is not None:
        params["saturation"] = saturation
    if hue is not None:
        params["hue"] = hue

    color_jitter = T_trans.ColorJitter(**params)

    def _apply(item):
        if "rgb" not in item.keys():
            return item

        rgb = item["rgb"]
        if rgb.ndim not in (4, 5):
            return item

        if rgb.shape[0] == 0:
            return item

        # The frames of (T, C, H, W) or (B, T, C, H, W), in row-major order.
        frames = rgb.reshape(-1, *rgb.shape[-3:])
        is_present = compute_frame_presence(frames).tolist()
        jittered = torch.stack([color_jitter(frame) if frame_is_present else frame
                                for frame, frame_is_present in zip(frames, is_present)])
        return type(item)(item, rgb=jittered.reshape(rgb.shape))

    return _apply
