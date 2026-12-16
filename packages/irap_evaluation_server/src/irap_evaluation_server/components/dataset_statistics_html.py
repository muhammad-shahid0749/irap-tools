"""The tables of the Datasets page (`dataset_statistics`): the splits of a dataset, the
attributes of a split, the overview of the classes of all attributes of a split, and the classes
of an attribute in each split.

The class statistics of a split that the account may not see
(`download_access.can_see_class_statistics`) are '–', and their columns cannot sort the rows,
since the order would reveal them.
"""

import dataclasses as dc
import html
import typing as T

import numpy as np
from irap_data.metadata import MAX_GAP_WITHIN_SEQUENCE_PIECE_M
from irap_data.reports.formatting import (
    format_class_count,
    format_count,
    format_effective_num_classes,
    format_ratio,
    format_road_length_km,
    format_sequence_length_range,
    format_share,
)
from irap_data.reports.statistics import (
    AttributeDistribution,
    compute_majority_accuracy,
    compute_total_variation_distance,
)

from ..dataset_statistics import EvaluationSetStatistics
from .formatting import (
    make_header_cell_html,
    make_table_html_from_header,
    make_table_html_from_header_rows,
    make_truncated_name_html,
)
from .row_sorting import RowSorting, SortColumn

#: The text of a value that the account may not see.
HIDDEN_VALUE_TEXT = "–"


def _make_number_cell_html(text: str, strength: float | None = None) -> str:
    """Make a `number` cell of an escaped text, shaded by `strength` in [0, 1] (`styles.css`)."""
    style = "" if strength is None or np.isnan(strength) else f' style="--strength: {strength:.3f}"'
    return f'<td class="number"{style}>{html.escape(text)}</td>'


# Splits ###########################################################################################

@dc.dataclass(frozen=True)
class SplitSummary:
    """The row of a split in the Splits table.

    Attributes:
        num_listed: The number of segments of the split in `splits.json`.
        is_private: `datasets.DatasetContext.is_private_split`.
        set_to_num_segments: Shared evaluation set name -> its number of segments, empty for an
            unlabeled split.
        statistics: The statistics of the shown evaluation set, None for an unlabeled split.
    """

    split: str
    num_listed: int
    is_private: bool
    set_to_num_segments: T.Mapping[str, int]
    statistics: EvaluationSetStatistics | None


def make_split_table_html(summaries: T.Sequence[SplitSummary],
                          set_name_to_label: T.Mapping[str, str], shown_set_label: str) -> str:
    """Make the table of the splits of a dataset.

    Args:
        set_name_to_label: The shared evaluation sets of the columns, by name, with their
            display names.
        shown_set_label: The display name of the set that the statistics describe.
    """
    of_set = f" of the {shown_set_label.lower()}"
    header_html = "".join([
        make_header_cell_html("Split"),
        make_header_cell_html("Segments", True, "All segments of the split."),
        *(make_header_cell_html(label, True, f"The segments of the {label.lower()}.")
          for label in set_name_to_label.values()),
        make_header_cell_html("Road sequences", True, f"The road sequences{of_set}."),
        make_header_cell_html("Segments per sequence", True,
                              f"Smallest / median / largest, over the road sequences{of_set}."),
        make_header_cell_html("Road length (km)", True,
                              f"The length of road that the segments{of_set} span, without"
                              f" stretches of over {MAX_GAP_WITHIN_SEQUENCE_PIECE_M:g} m"
                              f" without coded segments and without the coded segments outside"
                              f" the set, e.g. of other splits."),
        make_header_cell_html("Access", False,
                              "The labels and images of a private split are not shown, only"
                              " its counts and scores."),
    ])

    def make_row_html(summary: SplitSummary) -> str:
        set_cells = [format_count(summary.set_to_num_segments[n])
                     if n in summary.set_to_num_segments else "" for n in set_name_to_label]
        statistics = summary.statistics
        lengths = None if statistics is None else statistics.sequence_lengths
        sequence_cells = ["", "", ""] if lengths is None or not lengths.size else [
            format_count(lengths.size),
            format_sequence_length_range(lengths),
            format_road_length_km(statistics.road_length_m)]
        return (f"<tr><td>{html.escape(summary.split)}</td>"
                + "".join(map(_make_number_cell_html,
                              [format_count(summary.num_listed), *set_cells, *sequence_cells]))
                + f"<td>{'private' if summary.is_private else 'public'}</td></tr>")

    return make_table_html_from_header(header_html, [make_row_html(s) for s in summaries])


# Attributes #######################################################################################

@dc.dataclass(frozen=True)
class _AttributeColumn:
    """A column of the Attributes table.

    Attributes:
        header, title: With '{base}' for the name of the base split.
        get_value: Of the distribution of an attribute in the split and in the base split.
        reveals_classes: Whether the values reveal the classes of the labels, so that they are
            hidden in a split whose class statistics the account may not see.
        is_base_comparison: Whether the column compares the split with the base split, so that it
            is left out for the base split itself.
    """

    key: str
    header: str
    title: str
    get_value: T.Callable[[AttributeDistribution, AttributeDistribution], float]
    format_value: T.Callable[[float], str]
    reveals_classes: bool
    is_descending_first: bool
    is_base_comparison: bool = False


_ATTRIBUTE_COLUMNS = (
    _AttributeColumn("classes", "Classes", "The number of classes of the attribute.",
                     lambda d, _: d.num_classes, format_count, reveals_classes=False,
                     is_descending_first=True),
    _AttributeColumn("labeled", "Labeled", "The segments with a label of the attribute.",
                     lambda d, _: d.num_labeled, format_count, reveals_classes=False,
                     is_descending_first=False),
    _AttributeColumn("missing", "Without label", "The share of the segments without a label.",
                     lambda d, _: d.missing_share, format_share, reveals_classes=False,
                     is_descending_first=True),
    _AttributeColumn("present", "Present classes",
                     "The classes with at least one labeled segment.",
                     lambda d, _: d.num_classes - d.num_absent_classes, format_count,
                     reveals_classes=True, is_descending_first=False),
    _AttributeColumn("majority", "Majority share",
                     "The share of the labeled segments in the most frequent class: the accuracy"
                     " of always predicting it.",
                     lambda d, _: d.majority_share, format_share, reveals_classes=True,
                     is_descending_first=True),
    _AttributeColumn("imbalance", "Max:min",
                     "The ratio of the segments of the most and the least frequent present"
                     " class.",
                     lambda d, _: d.imbalance_ratio, format_ratio, reveals_classes=True,
                     is_descending_first=True),
    _AttributeColumn("effective", "Effective classes",
                     "The exponential of the entropy of the class shares: K for K equally"
                     " frequent classes, and 1 for a single class.",
                     lambda d, _: d.effective_num_classes, format_effective_num_classes,
                     reveals_classes=True, is_descending_first=False),
    _AttributeColumn("tvd", "TVD from {base}",
                     "The total variation distance between the class shares of the split and of"
                     " {base}: the share of the labels that would have to change class to"
                     " match.",
                     compute_total_variation_distance, format_share, reveals_classes=True,
                     is_descending_first=True, is_base_comparison=True),
    _AttributeColumn("base_majority", "{base} majority accuracy",
                     "The accuracy of always predicting the most frequent class of {base}.",
                     lambda d, base: compute_majority_accuracy(base, d), format_share,
                     reveals_classes=True, is_descending_first=False, is_base_comparison=True),
)


def make_attribute_table_html(
        split: str, base_split: str,
        split_to_distributions: T.Mapping[str, T.Mapping[str, AttributeDistribution]],
        split_to_shows_classes: T.Mapping[str, bool], attribute_sort: str,
        selected_attribute: str) -> str:
    """Make the table of the attributes of a split, in vocabulary order or sorted by a column
    (`row_sorting`). The rows have a `data-attribute-row` attribute with the attribute name, for
    a click handler.

    Args:
        base_split: The split that the others are compared with, e.g. 'train'.
        split_to_distributions: Split -> attribute -> its distribution, for `split` and
            `base_split`. The rows are the attributes of `split`.
        split_to_shows_classes: Split -> whether the account may see its class statistics
            (`download_access.can_see_class_statistics`), for `split` and `base_split`.
        attribute_sort: The row sort (`row_sorting`). A column that is not shown is ignored.
        selected_attribute: The attribute of the Classes table, whose row is marked.
    """
    columns = [c for c in _ATTRIBUTE_COLUMNS if not (c.is_base_comparison and split == base_split)]
    attribute_to_distribution = split_to_distributions[split]
    base_attribute_to_distribution = split_to_distributions[base_split]
    attributes = list(attribute_to_distribution)

    def is_shown(column: _AttributeColumn) -> bool:
        return not column.reveals_classes or (split_to_shows_classes[split] and (
            not column.is_base_comparison or split_to_shows_classes[base_split]))

    def get_value(column: _AttributeColumn, attribute: str) -> float:
        return column.get_value(attribute_to_distribution[attribute],
                                base_attribute_to_distribution[attribute])

    sorting = RowSorting({
        c.key: SortColumn({a: get_value(c, a) for a in attributes}, c.is_descending_first)
        for c in columns if is_shown(c)}, attribute_sort)
    header_html = sorting.make_unsorted_header_html("Attribute") + "".join(
        sorting.make_column_header_html(html.escape(c.header.format(base=base_split)),
                                        c.title.format(base=base_split), c.key)
        for c in columns)

    def make_row_html(attribute: str) -> str:
        cells = [c.format_value(get_value(c, attribute)) if is_shown(c) else HIDDEN_VALUE_TEXT
                 for c in columns]
        selected = ' class="selected"' if attribute == selected_attribute else ""
        return (f'<tr data-attribute-row="{html.escape(attribute)}"{selected}>'
                f"<td>{html.escape(attribute)}</td>"
                f'{"".join(map(_make_number_cell_html, cells))}</tr>')

    return make_table_html_from_header(header_html,
                                       [make_row_html(a) for a in sorting.sort(attributes)])


# Overview #########################################################################################

def make_attribute_overview_html(attribute_to_distribution: T.Mapping[str, AttributeDistribution],
                                 shows_classes: bool, selected_attribute: str) -> str:
    """Make the overview of the classes of all attributes of a split: a block of each attribute
    with a row of each class: its name, a bar as long as its share of the labeled segments, and
    its number of segments. A rare class has the shortest bar (`styles.css`), and a class without
    segments a red 0. The blocks flow into columns (`styles.css`), and have a
    `data-attribute-row` attribute with the attribute name, for `selectable_rows`.

    Args:
        attribute_to_distribution: The attributes of the blocks, with their distributions in the
            split, in vocabulary order.
        shows_classes: Whether the account may see the class statistics of the split
            (`download_access.can_see_class_statistics`). Without them, the blocks have only the
            class names.
        selected_attribute: The attribute of the Classes table, whose block is marked.
    """
    def make_class_row_html(d: AttributeDistribution, class_index: int) -> str:
        name_html = make_truncated_name_html(d.values[class_index])
        if not shows_classes:
            return f'{name_html}<span></span><span class="number">{HIDDEN_VALUE_TEXT}</span>'
        num_segments = int(d.num_segments[class_index])
        if not num_segments:
            return f'{name_html}<span></span><span class="number absent">0</span>'
        share = float(d.labeled_shares[class_index])
        return (f'{name_html}<span class="bar-track"><span class="bar"'
                f' style="width: {100 * share:.1f}%"></span></span>'
                f'<span class="number">{html.escape(format_class_count(num_segments, share))}'
                "</span>")

    def make_block_html(attribute: str) -> str:
        d = attribute_to_distribution[attribute]
        rows_html = ("".join(make_class_row_html(d, c) for c in range(d.num_classes))
                     if d.is_labeled else '<span class="muted">no labels</span>')
        selected = " selected" if attribute == selected_attribute else ""
        return (f'<div class="attribute-classes{selected}"'
                f' data-attribute-row="{html.escape(attribute)}">'
                f'<div class="attribute-name">{html.escape(attribute)}</div>'
                f'<div class="class-rows">{rows_html}</div></div>')

    return (f'<div class="class-overview">'
            f'{"".join(make_block_html(a) for a in attribute_to_distribution)}</div>')


# Classes ##########################################################################################

def make_class_table_html(split_to_distribution: T.Mapping[str, AttributeDistribution],
                          split_to_shows_classes: T.Mapping[str, bool]) -> str:
    """Make the table of the classes of an attribute, in vocabulary order, with their numbers of
    segments and road sequences in each split. A count is shaded by the share of the labeled
    segments of the split in the class.

    Args:
        split_to_distribution: The labeled splits, each with the distribution of the attribute.
        split_to_shows_classes: Split -> whether the account may see its class statistics
            (`download_access.can_see_class_statistics`).
    """
    first = next(iter(split_to_distribution.values()))
    splits = list(split_to_distribution)
    # A column group per count, with a column per split below it.
    group_header_html = (
        make_header_cell_html("Class", num_rows=2)
        + make_header_cell_html("iRAP code", True, num_rows=2)
        + make_header_cell_html("Segments", title="The segments of the class in each split, and"
                                " their share of the labeled segments of the split.",
                                num_columns=len(splits))
        + make_header_cell_html("Road sequences", title="The road sequences of each split with a"
                                " segment of the class.", num_columns=len(splits)))
    split_header_html = "".join(make_header_cell_html(s, True) for s in splits) * 2

    def make_segment_cell_html(split: str, class_index: int) -> str:
        if not split_to_shows_classes[split]:
            return _make_number_cell_html(HIDDEN_VALUE_TEXT)
        d = split_to_distribution[split]
        share = float(d.labeled_shares[class_index])
        return _make_number_cell_html(
            format_class_count(int(d.num_segments[class_index]), share), share)

    def make_sequence_cell_html(split: str, class_index: int) -> str:
        if not split_to_shows_classes[split]:
            return _make_number_cell_html(HIDDEN_VALUE_TEXT)
        return _make_number_cell_html(
            format_count(int(split_to_distribution[split].num_sequences[class_index])))

    rows = [f"<tr><td>{html.escape(value)}</td>"
            f"{_make_number_cell_html(str(first.irap_codes[c]))}"
            + "".join(make_segment_cell_html(s, c) for s in splits)
            + "".join(make_sequence_cell_html(s, c) for s in splits) + "</tr>"
            for c, value in enumerate(first.values)]
    return make_table_html_from_header_rows([group_header_html, split_header_html], rows)
