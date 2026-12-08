"""The context window of a road segment: the frames around it in its road sequence that a model
reads, and the ranges of positions around it whose segments must be present or in its split."""

import dataclasses as dc
import operator
import typing as T


def _get_span(offsets: T.Collection[int]) -> range:
    """Return the contiguous range from the smallest to the largest of `offsets`, empty for none."""
    return range(min(offsets), max(offsets) + 1) if offsets else range(0)


@dc.dataclass(frozen=True)
class ContextWindow:
    """The context offsets of a model and the contiguous ranges of positions that it requires.

    A context offset, or position, is relative to a segment in its road sequence: 0 is the segment
    itself and -1 the previous segment in driving order. The window of a segment is complete if
    every position in `required_range` is inside the road sequence and has an image, and every
    position in `in_split_range` is also in the split of the segment or in the other split of its
    group, i.e. the labeled or unlabeled counterpart of that split. A model with this window can
    predict the segments whose window is complete.

    The requirements are ranges because a road sequence has no gaps: a position between two
    required frames is required too, although its frame is not read. The frames at the offsets
    outside `required_range` are optional: such a frame is missing (see `missing_frames`) if its
    position is outside the road sequence or has no image.

    `required` and `optional_except_zero` make the two usual kinds of window.

    Attributes:
        offsets: The offsets of the frames of an example, in their order. They need not be
            contiguous.
        required_range: The positions that must be inside the road sequence and have an image,
            with step 1 and starting and ending at offsets. Empty for none, e.g. for the
            unknown window of a model.
        in_split_range: The positions whose segments must also be in the split group, with
            step 1, within `required_range` and starting and ending at offsets. Empty for none.

    Raises:
        TypeError: If a range is not a `range`.
        ValueError: If an offset occurs more than once, a range has a step other than 1 or does
            not start and end at offsets, or `in_split_range` is not within `required_range`.
    """

    offsets: tuple[int, ...]
    required_range: range
    in_split_range: range = range(0)

    def __post_init__(self):
        offsets = tuple(operator.index(offset) for offset in self.offsets)
        if len(set(offsets)) != len(offsets):
            raise ValueError(f"The context offsets {offsets} have duplicates.")
        object.__setattr__(self, "offsets", offsets)
        for name in ("required_range", "in_split_range"):
            positions = getattr(self, name)
            if not isinstance(positions, range):
                raise TypeError(f"The {name} {positions!r} is not a range.")
            if not positions:
                object.__setattr__(self, name, range(0))
            elif positions.step != 1 or {positions[0], positions[-1]} - set(offsets):
                raise ValueError(f"The {name} {positions} does not have step 1 and start and end"
                                 f" at context offsets {offsets}.")
        if self.in_split_range and not (
                self.in_split_range.start >= self.required_range.start
                and self.in_split_range.stop <= self.required_range.stop):
            raise ValueError(f"The in_split_range {self.in_split_range} is not within the"
                             f" required_range {self.required_range}.")

    @classmethod
    def required(cls, offsets: T.Iterable[int], *,
                 in_split_offsets: T.Iterable[int] = ()) -> "ContextWindow":
        """Make a window that requires the span of its offsets, so that no frame is optional.

        Args:
            offsets: The context offsets, in the order of the frames of an example.
            in_split_offsets: Those of `offsets` whose segments must also be in the split group,
                e.g. those whose model outputs a sequential model reads, since the outputs on
                training segments are optimistic. Their span is the `in_split_range`, so the
                positions between them must be in the split group too, e.g. -3 and -2 for
                (-4, -1, 0).

        Raises:
            ValueError: If an offset occurs more than once, or an in-split offset is not one of
                `offsets`.
        """
        offsets, in_split_offsets = tuple(offsets), frozenset(in_split_offsets)
        if outside := sorted(in_split_offsets - set(offsets)):
            raise ValueError(f"The in-split offsets {outside} are not among the context offsets"
                             f" {offsets}.")
        return cls(offsets, _get_span(offsets), _get_span(in_split_offsets))

    @classmethod
    def optional_except_zero(cls, offsets: T.Iterable[int]) -> "ContextWindow":
        """Make a window that requires only the segment itself: offset 0 is required and the
        other offsets are optional.

        Args:
            offsets: The context offsets, in the order of the frames of an example.

        Raises:
            ValueError: If an offset occurs more than once, or 0 is not one of `offsets`.
        """
        offsets = tuple(offsets)
        if 0 not in offsets:
            raise ValueError(f"The segment itself, offset 0, is not among the context offsets"
                             f" {offsets}.")
        return cls(offsets, range(0, 1))

    def __repr__(self) -> str:
        fields = [f"offsets={self.offsets}", f"required_range={self.required_range}"]
        if self.in_split_range:
            fields.append(f"in_split_range={self.in_split_range}")
        return f"{type(self).__name__}({', '.join(fields)})"

    @property
    def required_offsets(self) -> tuple[int, ...]:
        """The offsets in `required_range`, whose frames are present, in the order of `offsets`."""
        return tuple(offset for offset in self.offsets if offset in self.required_range)

    @property
    def in_split_offsets(self) -> tuple[int, ...]:
        """The offsets in `in_split_range`, in the order of `offsets`."""
        return tuple(offset for offset in self.offsets if offset in self.in_split_range)

    @property
    def optional_offsets(self) -> tuple[int, ...]:
        """The offsets outside `required_range`, whose frames may be missing, in the order of
        `offsets`."""
        return tuple(offset for offset in self.offsets if offset not in self.required_range)

    @property
    def has_optional_offsets(self) -> bool:
        """Whether an example may have missing frames."""
        return bool(self.optional_offsets)
