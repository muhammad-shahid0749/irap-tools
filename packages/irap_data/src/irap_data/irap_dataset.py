import functools
from pathlib import Path
import typing as T
import warnings
from types import SimpleNamespace

import numpy as np
import torch

from .context_window import ContextWindow
from .dataset import Dataset, SubDataset
from .lazy_dict import LazyDict
from .image_utils import (
    DEFAULT_FIT_MODE,
    FitMode,
    fit_to_size,
    float_rgb_to_uint8,
    hwc_to_chw_float_tensor,
    load_image_cv2,
)
from .metadata import (
    BH_DATASET_NAME,
    DATASET_PRESETS,
    NO_DATA_PATH,
    TRAINING_SPLIT,
    VIETNAM_DATASET_NAMES,
    VIETNAM_PRESET,
    IRAPMetadata,
    SubsetUnit,
    compute_num_labeled_per_attribute,
    get_default_dataset_dir,
    is_unlabeled_split,
    load_irap_metadata,
    load_ncontext_segment_ids,
    resolve_irap_paths,
    select_split_segments,
    select_split_subset,
)
from .missing_frames import check_has_required_offset, stack_frames

RGB_MEAN: tuple[float, float, float] = (0.53354913, 0.52727484, 0.48752149)
RGB_STD: tuple[float, float, float] = (0.20401913, 0.20417478, 0.25402164)
INPUT_DIM: tuple[int, int, int] = (384, 288, 3)
#: The segment itself, the previous segment and the one 4 segments back, all required.
DEFAULT_CONTEXT_WINDOW = ContextWindow.required((0, -1, -4))


class IRAPDataset(Dataset):
    """iRAP road sequence dataset for multi-attribute classification.

    Loads image sequences and corresponding road attribute labels for segments in a split. The
    segments are chosen by `metadata.select_split_segments`.

    Args:
        root: Dataset root directory containing image and sensor files.
        subset: Split name to load (e.g. 'train', 'val', 'test', 'unlabeled_train').
        metadata_dir: Directory containing metadata JSON files. If None, inferred
            from `root`. Not used if `metadata` is given.
        metadata: The loaded metadata files, to share them between the splits of a release.
        context_window: The offsets of the frames of an example, relative to its segment, and
            the ranges they require (see `context_window.ContextWindow`). An example has a missing
            frame (see `missing_frames`) at each optional offset whose position is outside the
            road sequence or has no image.
        mean: Channel means for RGB normalization.
        std: Channel standard deviations for RGB normalization.
        transforms: Optional transform mapping per modality.
        ncontext_segment_id_subset: Optional segment ID filter set.
        segment_id_subset: The segments that can be examples, e.g. a training subset, or None
            for all. Their context frames are not restricted (see
            `metadata.select_split_segments`), and `info` describes the kept examples.
        allow_missing_attributes: If True, missing or unmappable attribute labels are
            assigned `IGNORE_LABEL_INDEX` (-1) instead of discarding the segment.
        attributes: The attributes of the dataset (see `make_irap_data`).
        dataset_name: The release name, stored in `info` (see `make_irap_data`).

    `info` also holds `split` (= `subset`) and `context_window`, which transformations of the
    dataset keep, so that predictions can be traced back to the segments.

    Raises:
        ValueError: If `context_window` has no required offset (see
            `missing_frames.check_has_required_offset`).
    """

    # Canonical labeled subsets. The constructor accepts any key present in
    # `splits.json` (including `unlabeled_*` ones produced by the Vietnam prep
    # pipeline), but this tuple names the splits expected to carry labels.
    subsets = ("train", "val", "test")

    def __init__(
        self,
        root: str | Path,
        subset: str = "train",
        *,
        metadata_dir: str | Path | None = None,
        metadata: IRAPMetadata | None = None,
        context_window: ContextWindow = DEFAULT_CONTEXT_WINDOW,
        mean: T.Sequence[float] = RGB_MEAN,
        std: T.Sequence[float] = RGB_STD,
        transforms: T.Mapping[str, T.Callable] | None = None,
        ncontext_segment_id_subset: set[str] | None = None,
        segment_id_subset: T.Container[str] | None = None,
        allow_missing_attributes: bool = False,
        attributes: T.Sequence[str] | None = None,
        dataset_name: str | None = None,
    ) -> None:
        check_has_required_offset(context_window)
        self.transforms = transforms or {}
        self.root = Path(root)
        if metadata is None:
            metadata = load_irap_metadata(
                metadata_dir if metadata_dir is not None
                else self.root.parent / (self.root.name + "_METADATA")
            )
        self.metadata_dir = metadata.metadata_dir
        self.context_window = context_window

        selection = select_split_segments(
            metadata,
            subset,
            context_window=context_window,
            allow_missing_attributes=allow_missing_attributes,
            attributes=attributes,
            ncontext_segment_id_subset=ncontext_segment_id_subset,
            segment_id_subset=segment_id_subset,
        )

        self.seg_to_paths = {
            sid: {k: (None if v == NO_DATA_PATH else (self.root / v)) for k, v in d.items()}
            for sid, d in metadata.segment_id_to_data_paths_rel.items()
        }
        self.road_to_seq = metadata.road_id_to_segment_id_sequence
        self.seq_index = metadata.sequence_index
        self.segment_id_to_labels = selection.segment_id_to_labels
        self.segment_id_to_context_ids = selection.segment_id_to_context_ids
        self.segment_ids = list(selection.segment_ids)

        vocabulary = selection.vocabulary
        super().__init__(
            subset=subset,
            info=dict(
                problem="multi_attribute_classification",
                class_counts=vocabulary.class_counts,
                pixel_stats=SimpleNamespace(mean=np.array(mean), std=np.array(std)),
                attr_to_value_to_class_idx=vocabulary.attr_to_value_to_class_idx,
                attr_to_num_labeled=dict(selection.attr_to_num_labeled),
                segment_id_to_labels=self.segment_id_to_labels,
                segment_id_to_context_ids=self.segment_id_to_context_ids,
                segment_ids=self.segment_ids,
                metadata_dir=str(self.metadata_dir),
                dataset_name=dataset_name,
                split=subset,
                context_window=context_window,
            ),
        )

    def __len__(self) -> int:
        return len(self.segment_ids)

    @property
    def context_offsets(self) -> tuple[int, ...]:
        """The offsets of the frames of an example, in their order (`context_window.offsets`)."""
        return self.context_window.offsets

    def restrict_to_segments(self, segment_ids: T.Sequence[str]) -> SubDataset:
        """Return a dataset of the examples of `segment_ids`, in the given order, with an `info`
        that describes them.

        Indexing, `permute` and `split` keep the `info` of the whole split, whose `segment_ids`
        then do not match the examples. Here `info.segment_ids`, `segment_id_to_context_ids`
        and `attr_to_num_labeled` cover only `segment_ids`. `segment_id_to_labels` stays the
        superset of the whole split (see `SplitSelection`), and `split` is unchanged.

        Raises:
            ValueError: If a segment is not an example of this dataset or is given more than
                once.
        """
        segment_id_to_index = {sid: i for i, sid in enumerate(self.segment_ids)}
        if unknown := [sid for sid in segment_ids if sid not in segment_id_to_index]:
            raise ValueError(f"{len(unknown)} segments are not examples of {self.identifier},"
                             f" e.g. {unknown[:3]}.")
        if len(set(segment_ids)) != len(segment_ids):
            raise ValueError("Some segments are given more than once.")
        segment_ids = list(segment_ids)
        info = dict(
            self.info,
            segment_ids=segment_ids,
            segment_id_to_context_ids={sid: self.segment_id_to_context_ids[sid]
                                       for sid in segment_ids},
            attr_to_num_labeled=compute_num_labeled_per_attribute(
                list(self.info["attr_to_value_to_class_idx"]), self.segment_id_to_labels,
                segment_ids),
        )
        return SubDataset(self, [segment_id_to_index[sid] for sid in segment_ids], info=info)

    def load_frame(self, segment_id: str, kind: str = "rgb") -> torch.Tensor:
        """Load the single transformed `(C, H, W)` frame of a segment.

        The same decoding and transform an example's frames go through, for consumers
        that address frames by segment id rather than by example (feature extraction).

        Raises:
            KeyError: If the segment has no image of this kind.
        """
        path = self.seg_to_paths.get(segment_id, {}).get(kind)
        if path is None:
            raise KeyError(f"Segment {segment_id!r} has no {kind!r} image.")
        image = load_image_cv2(str(path))
        transform = self.transforms.get(kind)
        frame = transform(image) if transform is not None else hwc_to_chw_float_tensor(image)
        if not isinstance(frame, torch.Tensor):
            frame = torch.as_tensor(np.asarray(frame))
        return frame.float()

    def get_example(self, idx: int) -> dict:
        # `select_split_segments` selects only segments with a complete context window and an
        # entry in `segment_id_to_labels` (all `IGNORE_LABEL_INDEX` in unlabeled splits). The
        # context segments themselves need only an image, and a missing one is None.
        sid = self.segment_ids[idx]
        return dict(
            rgb=stack_frames([None if context_id is None else self.load_frame(context_id)
                              for context_id in self.segment_id_to_context_ids[sid]]),
            target=torch.LongTensor(self.segment_id_to_labels[sid]),
            segment_id=sid,
            sequence_id=self.seq_index[sid][0],
        )


def make_irap_data(
    *,
    dataset_dir: str | Path,
    metadata_dir: str | Path,
    context_window: ContextWindow = DEFAULT_CONTEXT_WINDOW,
    mean: T.Sequence[float] = RGB_MEAN,
    std: T.Sequence[float] = RGB_STD,
    input_dim_rgb: T.Sequence[int] = INPUT_DIM,
    fit_mode: FitMode = DEFAULT_FIT_MODE,
    transforms: T.Mapping[str, T.Callable] | None = None,
    ncontext_segment_id_subset: set[str] | None = None,
    use_ncontext_filter: bool = False,
    seg_to_res_path: str | Path | None = None,
    allow_missing_attributes: bool = False,
    dataset_name: str | None = None,
    attributes: T.Sequence[str] | None = None,
    train_subset_unit: SubsetUnit | None = None,
    train_subset_seed: int | None = None,
    train_subset_fraction: float | None = None,
):
    """Build iRAP datasets for all splits in a dataset metadata directory.

    Discovers splits from `splits.json` in `metadata_dir` and constructs an
    `IRAPDataset` instance for each split.

    Args:
        dataset_dir: Directory containing image and sensor data files.
        metadata_dir: Directory containing metadata JSON files (`splits.json`, etc.).
        context_window: The offsets of the frames of an example, relative to its segment, and
            what each requires (see `IRAPDataset`). With optional offsets, e.g.
            `ContextWindow.optional_except_zero((0, -1, -4))`, a segment whose context lacks
            images is kept, with missing frames, which a model has to recognize (see
            `missing_frames`).
        mean: Channel means for RGB normalization.
        std: Channel standard deviations for RGB normalization.
        input_dim_rgb: Target image dimensions (width, height, channels).
        fit_mode: How the default transform fits an image to `input_dim_rgb` (see
            `image_utils.fit_to_size`). The padding of `"fit_width"` has the color `mean`, so it is
            0 after standardization. iRAP-BH images have exactly the default size, so they pass
            through unchanged with every option except `"resize_width"` with another width.
        transforms: Custom transforms mapping by split name or single transform dict. If given,
            `input_dim_rgb` and `fit_mode` are not used.
        ncontext_segment_id_subset: Optional explicit set of segment IDs to include.
        use_ncontext_filter: Whether to apply N-context filtering from precomputed result files.
        seg_to_res_path: Directory containing precomputed `<split>.pickle` files for N-context
            filtering. Defaults to `<metadata_dir>/seg_to_res`.
        allow_missing_attributes: If True, missing or unmappable attribute labels are mapped
            to `IGNORE_LABEL_INDEX` (-1) rather than dropping the segment.
        dataset_name: The release name, a key of `IRAP_DATASET_FACTORIES`, stored in the
            `info` of the datasets. None for a directory that is not a known release.
        attributes: The attributes of the datasets, in order: the columns of the targets. The
            labels of other attributes are not read, so a segment that lacks only those is
            complete. None for all attributes of `attribute_metadata.json`.
        train_subset_unit: Restricts the examples of the training split (`TRAINING_SPLIT`) to a
            random subset of its labeled segments, in units of single segments ('segment') or of
            whole road sequences ('road'), or None for all (see `select_split_subset`). The
            other splits are whole, and the context frames are not restricted.
        train_subset_seed: The seed of the order of the units of the subset. The subsets of one
            seed and unit are nested.
        train_subset_fraction: The fraction of the labeled training segments in the subset.

    The arguments of the subset have no defaults, so that they are part of every call that
    makes one, e.g. of experiment names: a subset needs all three.

    Returns:
        LazyDict mapping split names to `IRAPDataset` instances.

    Raises:
        KeyError: If an attribute of `attributes` is not in `attribute_metadata.json`.
        ValueError: If only some of the arguments of a subset are given, or see
            `select_split_subset`.
    """
    subset_arguments = (train_subset_unit, train_subset_seed, train_subset_fraction)
    if len({v is None for v in subset_arguments}) > 1:
        raise ValueError(f"A training subset needs train_subset_unit, train_subset_seed and"
                         f" train_subset_fraction, got {subset_arguments}.")
    dataset_dir = Path(dataset_dir)
    metadata = load_irap_metadata(metadata_dir)
    train_segment_id_subset = None if train_subset_unit is None else select_split_subset(
        metadata, TRAINING_SPLIT, train_subset_unit, train_subset_seed, train_subset_fraction)

    # Unlabeled subsets (`unlabeled_train`, `unlabeled_val`, ...) appear only when the prep
    # pipeline wrote them. Iterating the file rather than a hardcoded tuple makes those splits
    # available transparently.
    split_names = list(metadata.splits)

    # Load segment ID filter from precomputed results if requested.
    # The pickle files only cover labeled segments, so this filter is applied
    # to labeled subsets only. Unlabeled subsets skip it.
    if use_ncontext_filter and ncontext_segment_id_subset is None:
        ncontext_segment_id_subset = (
            metadata.ncontext_segment_ids
            if seg_to_res_path is None
            else load_ncontext_segment_ids(
                seg_to_res_path, metadata.road_id_to_segment_id_sequence
            )
        )

    if transforms is None:
        target_wh = (int(input_dim_rgb[0]), int(input_dim_rgb[1]))
        fill_rgb = float_rgb_to_uint8(mean)
        per_kind: dict[str, T.Callable] = {}
        # Photometric jittering is handled in TrainerConfig, so loading is deterministic.
        per_kind["rgb"] = lambda img: hwc_to_chw_float_tensor(
            fit_to_size(img, target_wh, fit_mode, fill_rgb)
        )
        transforms = {split: per_kind for split in split_names}

    out = {}
    for split in split_names:
        out[split] = IRAPDataset(
            dataset_dir,
            split,
            metadata=metadata,
            transforms=transforms.get(split)
            if isinstance(transforms, dict)
            else transforms,
            context_window=context_window,
            mean=tuple(float(x) for x in mean),
            std=tuple(float(x) for x in std),
            # Pickle-driven N-context filtering doesn't cover unlabeled segments.
            ncontext_segment_id_subset=(
                None if is_unlabeled_split(split) else ncontext_segment_id_subset
            ),
            segment_id_subset=train_segment_id_subset if split == TRAINING_SPLIT else None,
            allow_missing_attributes=allow_missing_attributes,
            attributes=attributes,
            dataset_name=dataset_name,
        )
    return LazyDict(
        out
    )  # Not (yet) lazy actually. Used only for attribute access syntax.


def make_bh_data(
    *,
    dataset_dir: str | Path | None = None,
    metadata_dir: str | Path | None = None,
    use_ncontext_filter: bool,
    allow_missing_attributes: bool = DATASET_PRESETS[BH_DATASET_NAME].allow_missing_attributes,
    attributes: T.Sequence[str] | None = DATASET_PRESETS[BH_DATASET_NAME].attributes,
    **kwargs,
):
    """Build iRAP-BH dataset splits.

    Convenience wrapper around `make_irap_data` with the directories of `resolve_irap_paths`
    and the defaults of `DATASET_PRESETS[BH_DATASET_NAME]`.

    Args:
        use_ncontext_filter: Whether the labeled splits are restricted to the N-context subsets
            of the original code (see `load_ncontext_segment_ids`), as in Kačan et al. It has no
            default, so that the variant is part of every call, e.g. of experiment names.
        attributes: See `make_irap_data`. The default, the attributes of the release, makes
            the datasets of all builds and of iRAP-Vietnam compatible with each other and with
            the evaluation sets, although their `attribute_metadata.json` files differ.
    """
    dataset_dir, metadata_dir = resolve_irap_paths(
        dataset_dir=dataset_dir, metadata_dir=metadata_dir
    )
    return make_irap_data(
        dataset_dir=dataset_dir,
        metadata_dir=metadata_dir,
        use_ncontext_filter=use_ncontext_filter,
        allow_missing_attributes=allow_missing_attributes,
        dataset_name=BH_DATASET_NAME,
        attributes=attributes,
        **kwargs,
    )


def make_bih_data(**kwargs):
    """Deprecated: use `make_bh_data`."""
    warnings.warn(
        "make_bih_data is deprecated. Use make_bh_data.",
        DeprecationWarning,
        stacklevel=2,
    )
    return make_bh_data(**kwargs)


def make_vietnam_data(
    *,
    dataset_name: str,
    dataset_dir: str | Path | None = None,
    metadata_dir: str | Path | None = None,
    allow_missing_attributes: bool = VIETNAM_PRESET.allow_missing_attributes,
    attributes: T.Sequence[str] | None = VIETNAM_PRESET.attributes,
    **kwargs,
):
    """Build iRAP-Vietnam dataset splits.

    Convenience wrapper around `make_irap_data` with the default directory
    `get_default_dataset_dir(dataset_name)`, colocated metadata, and the defaults of
    `VIETNAM_PRESET`.

    Args:
        dataset_name: The build, one of `VIETNAM_DATASET_NAMES`. It has no default, so that the
            build is part of every call, e.g. of experiment names. It is not checked against the
            files of `dataset_dir`.
        dataset_dir: Dataset root directory. If None, resolved from environment.
        metadata_dir: None or `dataset_dir`, as iRAP-Vietnam keeps its metadata in the dataset
            directory. It is a parameter for the common interface of `IRAP_DATASET_FACTORIES`.
        allow_missing_attributes: Whether to retain segments with missing attribute codes
            by assigning `IGNORE_LABEL_INDEX`.
        attributes: See `make_bh_data`.
        **kwargs: Additional keyword arguments forwarded to `make_irap_data`.

    Returns:
        LazyDict mapping split names to `IRAPDataset` instances.

    Raises:
        ValueError: If `dataset_name` is not one of `VIETNAM_DATASET_NAMES`.
    """
    if dataset_name not in VIETNAM_DATASET_NAMES:
        raise ValueError(f"Unknown iRAP-Vietnam dataset {dataset_name!r}."
                         f" Choose from {list(VIETNAM_DATASET_NAMES)}.")
    if dataset_dir is None:
        dataset_dir = get_default_dataset_dir(dataset_name)
    if metadata_dir is not None and Path(metadata_dir) != Path(dataset_dir):
        raise ValueError(
            "metadata_dir should not be passed explicitly or should be the same as dataset_dir"
        )

    data = make_irap_data(
        dataset_dir=dataset_dir,
        metadata_dir=dataset_dir,
        allow_missing_attributes=allow_missing_attributes,
        dataset_name=dataset_name,
        attributes=attributes,
        **kwargs,
    )

    if "test" in data and len(data["test"]) == 0:
        print(
            "Warning: The 'test' split of the iRAP Vietnam dataset is empty and will be removed from the returned dataset dict."
        )
        del data["test"]

    return data


# Registry of iRAP release presets. Single source of truth for the dataset-name
# strings used by CLI tools (vlm_inference, agent_classify, ...). Like `DATASET_PRESETS`, they do
# not apply the N-context filter.
IRAP_DATASET_FACTORIES = {
    BH_DATASET_NAME: functools.partial(make_bh_data, use_ncontext_filter=False),
    **{name: functools.partial(make_vietnam_data, dataset_name=name)
       for name in VIETNAM_DATASET_NAMES},
}


def make_irap_data_by_name(name: str, **kwargs):
    """Build an iRAP dataset dict by dataset name, a key of :data:`IRAP_DATASET_FACTORIES`.

    Thin dispatch over :data:`IRAP_DATASET_FACTORIES`; forwards ``kwargs`` to the
    selected preset. Raises ``ValueError`` for an unknown name.
    """
    try:
        factory = IRAP_DATASET_FACTORIES[name]
    except KeyError:
        raise ValueError(
            f"Unknown iRAP dataset {name!r}. Choose from {sorted(IRAP_DATASET_FACTORIES)}."
        ) from None
    return factory(**kwargs)
