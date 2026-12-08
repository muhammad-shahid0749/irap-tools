from types import SimpleNamespace
import typing as T
from pathlib import Path

import numpy as np
import torch

from .context_window import ContextWindow
from .dataset import Dataset

from .irap_dataset import DEFAULT_CONTEXT_WINDOW, RGB_MEAN, RGB_STD, INPUT_DIM
from .image_utils import (
    DEFAULT_FIT_MODE,
    FitMode,
    fit_to_size,
    float_rgb_to_uint8,
    hwc_to_chw_float_tensor,
    load_image_cv2,
)
from .missing_frames import check_has_required_offset, stack_frames


class InferenceImageDataset(Dataset):
    """
    Dataset for running inference on arbitrary images with temporal context.

    Unlike IRAPDataset, this dataset:
    - Does NOT require labels (for pure inference without ground truth)
    - Uses alphabetical order of images to determine temporal context
    - Borrows attribute metadata from a reference dataset or explicit config

    Context window example:
        With the offsets (0, -1, -4), the example of the image at index i has the images at
        i, i-1 and i-4. An image is an example if its required offsets fall inside the image
        sequence, so `ContextWindow.required((0, -1, -4))` excludes the first 4 images, and
        `ContextWindow.optional_except_zero((0, -1, -4))` keeps them, with missing frames.

    Example usage:
        # From folder with context matching IRAPDataset
        ds = InferenceImageDataset.from_folder(
            "/path/to/images",
            reference_dataset=bh_test,
            context_window=ContextWindow.required((0, -1, -4)),
        )
    """

    def __init__(
        self,
        image_paths: T.Sequence[Path],
        *,
        attr_to_value_to_class_idx: dict[str, dict[str, int]],
        class_counts: tuple[int, ...],
        context_window: ContextWindow = DEFAULT_CONTEXT_WINDOW,
        mean: T.Sequence[float] = RGB_MEAN,
        std: T.Sequence[float] = RGB_STD,
        input_size: tuple[int, int] = (INPUT_DIM[0], INPUT_DIM[1]),  # (W, H)
        fit_mode: FitMode = DEFAULT_FIT_MODE,
    ):
        """
        Args:
            image_paths: Ordered sequence of image paths (alphabetical order assumed).
            attr_to_value_to_class_idx: Attribute metadata for decoding predictions.
            class_counts: Number of classes per attribute.
            context_window: The offsets of the frames of an example, in their order (so
                (0, -1, -4) gives [img_0, img_-1, img_-4]), and the ranges they require. An
                optional offset that reaches past the first or the last image gives a missing
                frame (see `missing_frames`).
            mean, std: Normalization stats (used by input adapter, stored in info).
            input_size: Target image size (W, H).
            fit_mode: How an image is fitted to `input_size`, as in `make_irap_data`.

        Raises:
            ValueError: If `context_window` has no required offset (see
                `missing_frames.check_has_required_offset`), or an in-split offset other than
                0: the images of a folder have no splits.
        """
        check_has_required_offset(context_window)
        if set(context_window.in_split_range) - {0}:
            raise ValueError(f"The context window has the in-split range"
                             f" {context_window.in_split_range}, but the images of a folder have"
                             f" no splits.")
        all_image_paths = [Path(p) for p in image_paths]
        self.context_window = context_window
        self.input_size = input_size
        self.fit_mode = fit_mode
        self._fill_rgb = float_rgb_to_uint8(mean)

        # The images whose required context range falls inside the image sequence. It is not
        # empty, as checked above.
        required_range = context_window.required_range
        num_images = len(all_image_paths)
        self.valid_indices: list[int] = [
            idx for idx in range(num_images)
            if 0 <= idx + required_range.start and idx + required_range.stop <= num_images]

        self.all_image_paths = all_image_paths

        super().__init__(
            subset="inference",
            info=dict(
                problem="multi_attribute_classification",
                class_counts=class_counts,
                pixel_stats=SimpleNamespace(mean=np.array(mean), std=np.array(std)),
                attr_to_value_to_class_idx=attr_to_value_to_class_idx,
            ),
        )

        print(
            f"[InferenceImageDataset] {len(all_image_paths)} images, "
            f"{len(self.valid_indices)} with valid context (sequence={self.context_offsets})"
        )

    def __len__(self) -> int:
        return len(self.valid_indices)

    @property
    def context_offsets(self) -> tuple[int, ...]:
        """The offsets of the frames of an example, in their order (`context_window.offsets`)."""
        return self.context_window.offsets

    def _load_frame(self, image_idx: int) -> torch.Tensor:
        image = load_image_cv2(str(self.all_image_paths[image_idx]))
        return hwc_to_chw_float_tensor(
            fit_to_size(image, self.input_size, self.fit_mode, self._fill_rgb))

    def get_example(self, idx: int) -> dict:
        img_idx = self.valid_indices[idx]
        num_images = len(self.all_image_paths)
        # A context position outside the image sequence, which only an optional offset can
        # have, is a missing frame.
        frames = [self._load_frame(i) if 0 <= i < num_images else None
                  for i in (img_idx + offset for offset in self.context_offsets)]
        return dict(rgb=stack_frames(frames), segment_id=self.all_image_paths[img_idx].stem)

    @classmethod
    def from_folder(
        cls,
        folder: str | Path,
        *,
        reference_dataset=None,
        attr_to_value_to_class_idx: dict | None = None,
        class_counts: tuple[int, ...] | None = None,
        context_window: ContextWindow = DEFAULT_CONTEXT_WINDOW,
        extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp"),
        **kwargs,
    ) -> "InferenceImageDataset":
        """
        Create dataset from a folder of images.

        Images are sorted alphabetically to determine temporal order.
        Only the images whose required context offsets are in bounds are included.

        Args:
            folder: Path to folder containing images.
            reference_dataset: A IRAPDataset to copy metadata from (alternative to explicit args).
            attr_to_value_to_class_idx: Explicit attribute metadata (if no reference_dataset).
            class_counts: Explicit class counts (if no reference_dataset).
            context_window: The offsets of the frames and what each requires (see `__init__`).
            extensions: Image file extensions to include.
            **kwargs: Additional arguments passed to __init__.
        """
        folder = Path(folder).expanduser().resolve()
        if not folder.is_dir():
            raise ValueError(f"Not a directory: {folder}")

        # Collect image paths in alphabetical order
        image_paths = sorted([
            p for p in folder.iterdir()
            if p.suffix.lower() in extensions
        ])
        if not image_paths:
            raise ValueError(f"No images with extensions {extensions} found in {folder}")

        # Get metadata
        if reference_dataset is not None:
            attr_to_value_to_class_idx = reference_dataset.info.attr_to_value_to_class_idx
            class_counts = reference_dataset.info.class_counts
        elif attr_to_value_to_class_idx is None or class_counts is None:
            raise ValueError(
                "Either reference_dataset or both attr_to_value_to_class_idx and class_counts must be provided"
            )

        return cls(
            image_paths,
            attr_to_value_to_class_idx=attr_to_value_to_class_idx,
            class_counts=class_counts,
            context_window=context_window,
            **kwargs,
        )
