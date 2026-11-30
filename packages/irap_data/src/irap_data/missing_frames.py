"""The marker of a missing context frame in the frames of an example.

A context position that is outside the road sequence or has no image, which only an optional
offset of a `context_window.ContextWindow` can be, holds a missing frame: a frame of the shape of
the present frames whose values are all NaN. So the frames of an example stay one `(S, C, H, W)`
tensor, which batching, resizing and color jitter handle like any other, and a model finds the
missing frames with `compute_frame_presence`. A real image has no NaN values, and a consumer
that does not expect missing frames computes NaN outputs from them rather than plausible ones.
"""

import typing as T

import torch

from .context_window import ContextWindow


def check_has_required_offset(context_window: ContextWindow) -> None:
    """Check that every example with the frames of `context_window` has a present frame.

    Raises:
        ValueError: If no offset of the window is required, so that all frames of an example
            could be missing.
    """
    if not context_window.required_offsets:
        raise ValueError(f"{context_window} has no required offset, so all frames of an example"
                         f" could be missing.")


def make_missing_frame_like(frame: torch.Tensor) -> torch.Tensor:
    """Make a missing frame with the shape, dtype and device of `frame`.

    Args:
        frame: `(C, H, W)` floating-point frame, or `(..., C, H, W)` frames, for as many missing
            frames.
    """
    return torch.full_like(frame, torch.nan)


def stack_frames(frames: T.Sequence[torch.Tensor | None]) -> torch.Tensor:
    """Stack `(C, H, W)` frames into an `(S, C, H, W)` tensor, with a missing frame for each None.

    Raises:
        ValueError: If every frame is None, so that the shape of a missing frame is unknown.
    """
    present_frames = [frame for frame in frames if frame is not None]
    if not present_frames:
        raise ValueError(f"All {len(frames)} frames are missing.")
    if len(present_frames) == len(frames):
        return torch.stack(present_frames)
    missing_frame = make_missing_frame_like(present_frames[0])
    return torch.stack([missing_frame if frame is None else frame for frame in frames])


def compute_frame_presence(frames: torch.Tensor) -> torch.Tensor:
    """Return whether each frame is present, i.e. not a missing frame, whose values are all NaN.

    Args:
        frames: `(..., C, H, W)` floating-point frames.

    Returns:
        `(...)` bool on the CPU, False for the missing frames. Callers branch on these values, so
        they are copied from the device here, in a single transfer.

    Raises:
        ValueError: If a frame has NaN values but is not a missing frame.
    """
    num_nan_values = frames.isnan().sum(dim=(-3, -2, -1)).cpu()
    num_frame_values = frames.shape[-3:].numel()
    if ((num_nan_values > 0) & (num_nan_values < num_frame_values)).any():
        raise ValueError("A frame has NaN values, but not only NaN values, as a missing frame has.")
    return num_nan_values == 0
