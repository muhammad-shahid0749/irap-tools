"""The marker of a missing context frame in the frames of an example.

A context position that is outside the road sequence or has no image, which only an optional
offset of a `context_window.ContextWindow` can be, holds a missing frame: a frame of the shape of
the present frames whose values are all NaN. So the frames of an example stay one `(S, C, H, W)`
tensor, which batching, resizing and color jitter handle like any other, and a model finds the
missing frames with `compute_frame_presence`. A real image has no NaN values, and a consumer
that does not expect missing frames computes NaN outputs from them rather than plausible ones.

The frame functions `stack_frames` and `compute_frame_presence` are built on `insert_missing_items`
and `compute_item_presence`, which apply the marker to items of any shape, e.g. also to the
per-segment outputs of a model that a sequential model reads. `insert_missing_items` refuses
present items with NaN values, so that a present item cannot be taken for a missing one.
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


def insert_missing_items(present_items: torch.Tensor,
                         is_present: T.Sequence[bool]) -> torch.Tensor:
    """Return `(S, ...)` items with `present_items` in order at the present positions and a
    missing item at the others, or `present_items` itself if all positions are present.

    Args:
        present_items: The `(P, ...)` floating-point items at the P present positions.
        is_present: Whether each of the S positions is present.

    Raises:
        ValueError: If the number of present positions is not P, or a present item has a NaN
            value.
    """
    present_positions = [i for i, present in enumerate(is_present) if present]
    if len(present_positions) != len(present_items):
        raise ValueError(f"There are {len(present_items)} present items for"
                         f" {len(present_positions)} present positions.")
    if present_items.isnan().any():
        raise ValueError("A present item has NaN values, which mark a missing item.")
    if len(present_positions) == len(is_present):
        return present_items
    items = present_items.new_full((len(is_present), *present_items.shape[1:]), torch.nan)
    items[present_positions] = present_items
    return items


def stack_frames(frames: T.Sequence[torch.Tensor | None]) -> torch.Tensor:
    """Stack `(C, H, W)` frames into an `(S, C, H, W)` tensor, with a missing frame for each None.

    Raises:
        ValueError: If every frame is None, so that the shape of a missing frame is unknown.
    """
    present_frames = [frame for frame in frames if frame is not None]
    if not present_frames:
        raise ValueError(f"All {len(frames)} frames are missing.")
    return insert_missing_items(torch.stack(present_frames), [f is not None for f in frames])


def compute_item_presence(items: torch.Tensor, num_item_dims: int) -> torch.Tensor:
    """Return whether each item is present, i.e. not a missing item, whose values are all NaN.

    Args:
        items: `(..., *item_shape)` floating-point items, whose last `num_item_dims` dimensions
            are those of an item.
        num_item_dims: The number of dimensions of an item, at least 1, e.g. 3 for `(C, H, W)`
            frames and 1 for vectors.

    Returns:
        `(...)` bool on the CPU, False for the missing items. Callers branch on these values, and
        the check of the items needs them on the CPU too, so the NaN counts of the items are
        copied from the device here, in a single transfer.

    Raises:
        ValueError: If `num_item_dims` is not positive, or an item has NaN values but is not a
            missing item.
    """
    if num_item_dims < 1:
        raise ValueError(f"num_item_dims={num_item_dims} is not positive.")
    num_nan_values = items.isnan().flatten(-num_item_dims).sum(-1).cpu()
    num_item_values = items.shape[-num_item_dims:].numel()
    if ((num_nan_values > 0) & (num_nan_values < num_item_values)).any():
        raise ValueError("An item has NaN values, but not only NaN values, as a missing item has.")
    return num_nan_values == 0


def compute_frame_presence(frames: torch.Tensor) -> torch.Tensor:
    """Return whether each `(C, H, W)` frame of `(..., C, H, W)` frames is present, as a `(...)`
    bool on the CPU (see `compute_item_presence`)."""
    return compute_item_presence(frames, num_item_dims=3)
