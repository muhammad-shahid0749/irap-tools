"""Display texts and HTML fragments shared by the pages."""

import html
import typing as T
from datetime import datetime

import irap_evaluation as ie

from ..archive import ActionLogEntry, Model, Submission
from ..header_fields import CHANGE_FIELDS
from .routes import get_method_page_path, get_model_page_path

#: The display name of each evaluation set (`datasets.EVALUATION_SET_NAMES`).
EVALUATION_SET_LABELS = {ie.REFERENCE_SET_NAME: "Reference set", ie.FULL_SET_NAME: "Full set",
                         ie.MODEL_COMPATIBLE_SET_NAME: "Model-compatible set"}

_ACTION_DETAIL_LABELS = {"file_name": "File", "archive_member": "File in the archive",
                         "notes": "Notes", "uploaded_file_sha256": "SHA-256 of the uploaded file",
                         "replaced_submission_id": "Replaced file",
                         "members": "Members", "segment_combination": "Combined segments",
                         "attribute_combination": "Combined attributes",
                         "class_pseudo_count": "Class pseudo count",
                         "old_description": "Old description", "description": "Description",
                         "old_display_name": "Old display name", "display_name": "Display name",
                         "split": "Split", "by": "Part of",
                         **{f"original_{f.name}": f"{f.label} in the file"
                            for f in CHANGE_FIELDS.values()},
                         **{f"old_{f}": f"Old {ie.get_model_field_name(f)}"
                            for f in ie.TRAINING_DATA_FIELDS},
                         **{f: ie.get_model_field_name(f).capitalize()
                            for f in ie.TRAINING_DATA_FIELDS}}


def format_utc_time(time: datetime) -> str:
    return time.strftime("%Y-%m-%d %H:%M UTC")


def format_splits(splits: T.Sequence[str] | None) -> str:
    """Format training or early stopping splits, or other training datasets
    (`irap_evaluation.ModelInfo`): 'unknown' for None, 'none' for ()."""
    if splits is None:
        return "unknown"
    return ", ".join(splits) or "none"


def format_training_split_rows(info: ie.ModelInfo | None) -> dict[str, str]:
    """Format the training and early stopping splits and the other training datasets of a model
    as rows of details (`create_key_values`), '–' without model info."""
    return {ie.get_model_field_name(f).capitalize():
                "–" if info is None else format_splits(getattr(info, f))
            for f in ie.TRAINING_DATA_FIELDS}


def make_split_options(splits: T.Iterable[str],
                       split_to_segment_ids: T.Mapping[str, T.Sequence[str]]) -> dict[str, str]:
    """Make the options of a split select: each split with its number of segments.

    Args:
        split_to_segment_ids: Has the splits, e.g. `irap_data.metadata.IRAPMetadata.splits`.
    """
    return {s: f"{s} ({len(split_to_segment_ids[s])})" for s in splits}


def make_evaluation_set_options(
        name_to_num_segments: T.Mapping[str, int],
        labels: T.Mapping[str, str] = EVALUATION_SET_LABELS) -> dict[str, str]:
    """Make the options of an evaluation set select: the display names, with the numbers of
    segments of the sets that have one, i.e. not of the model-compatible set, which depends on
    the model.

    Args:
        name_to_num_segments: Evaluation set name -> its number of segments.
        labels: Evaluation set name -> its display name.
    """
    return {n: f"{l} ({name_to_num_segments[n]})" if n in name_to_num_segments else l
            for n, l in labels.items()}


def format_evaluation_set_title(name: str, context_window_text: str) -> str:
    """Format the title of the scores on an evaluation set, with the context offsets and
    in-split offsets (`datasets.format_context_window`) on the model-compatible set."""
    if name in ie.SHARED_EVALUATION_SET_NAMES:
        return EVALUATION_SET_LABELS[name]
    return f"{EVALUATION_SET_LABELS[name]}, context offsets {context_window_text}"


#: The mark of a class set (`irap_evaluation.ClassSet`) after the base of a metric name, e.g.
#: amF1' for `amF1_lp`, as in the iRAP-Vietnam paper.
_CLASS_SET_MARKS: dict[ie.ClassSet, str] = {"labeled": "", "labeled_or_predicted": "'",
                                            "all": "*"}
_OPERATOR_SYMBOLS = {"<=": "≤", ">=": "≥"}


def _split_metric_name(metric_name: str) -> tuple[str, list[str]]:
    """Split a metric name into its head, the prefix and the base with the mark of its class set
    (`_CLASS_SET_MARKS`), and the restrictions of its classes, e.g. ("amF1'", ["supp≥5"]) for
    `amF1_lp_supp5`. `_suppN` is written like the class condition `_{supp>=N}` that it equals."""
    parsed = ie.parse_metric_name(metric_name)
    head = (f"{parsed.attribute_aggregation or ''}{parsed.base}"
            f"{_CLASS_SET_MARKS[parsed.class_set]}")
    restrictions = [] if parsed.min_support is None else [f"supp≥{parsed.min_support}"]
    if (condition := parsed.class_condition) is not None:
        operator = _OPERATOR_SYMBOLS.get(condition.operator, condition.operator)
        restrictions.append(f"{condition.per_class_metric}{operator}{condition.threshold:g}")
    return head, restrictions


def format_metric_name(metric_name: str) -> str:
    """Format a metric name for plain text, e.g. a select option: "amF1' (supp≥5)" for
    `amF1_lp_supp5` (`_split_metric_name`)."""
    head, restrictions = _split_metric_name(metric_name)
    return f"{head} ({', '.join(restrictions)})" if restrictions else head


def make_metric_name_html(metric_name: str) -> str:
    """Make the HTML of a metric name with its class restrictions as a subscript, e.g.
    "amF1'<sub>supp≥5</sub>" for `amF1_lp_supp5` (`_split_metric_name`)."""
    head, restrictions = _split_metric_name(metric_name)
    subscript = f"<sub>{html.escape(', '.join(restrictions))}</sub>" if restrictions else ""
    return f"{html.escape(head)}{subscript}"


def make_link_html(path: str, text: str) -> str:
    return f'<a href="{html.escape(path)}">{html.escape(text)}</a>'


def make_model_link_html(model_id: int, text: str, split: str = "",
                         attributes: T.Sequence[str] = ()) -> str:
    """Make a link to the Model page (`routes.get_model_page_path`) with an escaped text."""
    return make_link_html(get_model_page_path(model_id, split, attributes), text)


def make_method_link_html(dataset: str, method_name: str, text: str, split: str = "",
                          attributes: T.Sequence[str] = ()) -> str:
    """Make a link to the Method page (`routes.get_method_page_path`) with an escaped text."""
    return make_link_html(get_method_page_path(dataset, method_name, split, attributes), text)


def make_unscored_files_html(unscored: T.Iterable[tuple[Submission, str]],
                             get_label: T.Callable[[Submission], str]) -> str:
    """Make a line per submission without current scores, with a link to its Model page and the
    reason (`scoring_worker.SubmissionScorings.list_unscored`)."""
    return "".join(f"<div>{make_truncated_model_link_html(s.model.id, get_label(s), s.split)}:"
                   f" {html.escape(reason)}</div>" for s, reason in unscored)


def make_truncated_name_html(name: str, content_html: str | None = None) -> str:
    """Make a `truncated-name` (`styles.css`) of the escaped name, or of `content_html`, e.g. a
    link with the name as its text, with the name as its tooltip."""
    escaped_name = html.escape(name)
    content_html = escaped_name if content_html is None else content_html
    return f'<div class="truncated-name" title="{escaped_name}">{content_html}</div>'


def make_truncated_model_link_html(model_id: int, label: str, split: str = "") -> str:
    """Make a link to the Model page (`make_model_link_html`) whose text is a model label, cut
    off if it is long (`make_truncated_name_html`)."""
    return make_truncated_name_html(label, make_model_link_html(model_id, label, split))


def make_code_spans_html(text: str) -> str:
    """Escape `text` and put each span between backticks in `<code>`, e.g. a file name in a
    note.

    Raises:
        ValueError: If a backtick is unpaired.
    """
    parts = text.split("`")
    if len(parts) % 2 == 0:
        raise ValueError(f"Unpaired backtick in {text!r}.")
    return "".join(f"<code>{html.escape(p)}</code>" if i % 2 == 1 else html.escape(p)
                   for i, p in enumerate(parts))


def make_table_html(header_cells: T.Sequence[str], rows: T.Sequence[str],
                    number_headers: T.Collection[str] = (),
                    header_titles: T.Mapping[str, str] | None = None) -> str:
    """Make a `data-table` (`styles.css`) of escaped header texts and `<tr>` rows.

    Args:
        number_headers: The headers of the columns of `number` cells, which are right-aligned like
            the cells.
        header_titles: Header -> its tooltip, e.g. a description of a metric.

    Raises:
        ValueError: If a header in `number_headers` or `header_titles` is not in `header_cells`.
    """
    header_titles = header_titles or {}
    if unknown := (set(number_headers) | set(header_titles)) - set(header_cells):
        raise ValueError(f"Headers not in the header: {sorted(unknown)}.")
    return make_table_html_from_header(
        "".join(make_header_cell_html(c, c in number_headers, header_titles.get(c, ""))
                for c in header_cells), rows)


def make_data_click_js_handler(data_attribute: str) -> str:
    """Make the JavaScript handler of a click on an element of many clickable items, e.g. the
    buttons of an HTML list, which emits the value of `data_attribute`, e.g. 'data-segment', of
    the clicked item, so that one handler serves all items."""
    return (f"(e) => {{ const item = e.target.closest('[{data_attribute}]');"
            f" if (item) emit(item.getAttribute('{data_attribute}')); }}")


def make_title_attribute(title: str) -> str:
    """Make a ` title="…"` attribute of an escaped tooltip, or '' if `title` is ''."""
    return f' title="{html.escape(title)}"' if title else ""


def make_header_cell_html(text: str, is_number: bool = False, title: str = "", *,
                          num_columns: int = 1, num_rows: int = 1) -> str:
    """Make a `<th>` of an escaped text, right-aligned like the cells if it is the header of
    `number` cells.

    Args:
        title: The tooltip, e.g. a description of a metric, or '' for none.
        num_columns: The number of columns that it spans, e.g. those of a column group in a
            header of several rows (`make_table_html_from_header_rows`).
        num_rows: The number of header rows that it spans.
    """
    attributes = ((' class="number"' if is_number else "")
                  + (f' colspan="{num_columns}"' if num_columns > 1 else "")
                  + (f' rowspan="{num_rows}"' if num_rows > 1 else ""))
    return f"<th{attributes}{make_title_attribute(title)}>{html.escape(text)}</th>"


def make_table_html_from_header(header_html: str, rows: T.Sequence[str]) -> str:
    """Make a `data-table` (`styles.css`) of `<th>` header cells and `<tr>` rows."""
    return make_table_html_from_header_rows([header_html], rows)


def make_table_html_from_header_rows(header_rows_html: T.Sequence[str],
                                     rows: T.Sequence[str]) -> str:
    """Make a `data-table` (`styles.css`) of header rows of `<th>` cells and `<tr>` rows."""
    header_html = "".join(f"<tr>{h}</tr>" for h in header_rows_html)
    return (f'<table class="data-table"><thead>{header_html}</thead>'
            f'<tbody>{"".join(rows)}</tbody></table>')


def make_ensemble_members_html(members: T.Sequence[T.Mapping[str, T.Any]]) -> str:
    """Format the members of an ensemble from the details of its action (`ensembles`), with
    links to their models."""
    return ", ".join(f"{make_truncated_model_link_html(m['model_id'], m['label'])}"
                     f" #{m['submission_id']} (weight {m['weight']:g})" for m in members)


def _make_action_details_html(details: T.Mapping[str, T.Any]) -> str:
    def to_html(key: str, value: T.Any) -> str:
        if key == "members":
            return make_ensemble_members_html(value)
        if key == "replaced_submission_id":
            return f"#{value}"
        if key == "by":
            return _ACTION_TEXTS[value]
        if field := CHANGE_FIELDS.get(key.removeprefix("old_").removeprefix("original_")):
            return html.escape(field.describe(value))
        if isinstance(value, list):
            return "<br>".join(html.escape(str(v)) for v in value) or "–"
        return html.escape("–" if value in (None, "") else str(value))

    return "".join(f'<div><span class="muted">{html.escape(_ACTION_DETAIL_LABELS.get(k, k))}:'
                   f"</span> {to_html(k, v)}</div>" for k, v in details.items())


#: The text of each `archive.ActionKind` and of the action that did another, its detail "by"
#: (e.g. `ModelArchive.delete_method`), in the action log.
_ACTION_TEXTS = {"upload": "upload", "ensemble": "ensemble", "baseline": "add baseline",
                 "delete": "delete file",
                 "delete_model": "delete model", "edit_description": "edit description",
                 "edit_method_display_name": "edit method display name",
                 "edit_training_data": "edit training data", "delete_method": "delete method"}


def make_action_table_html(entries: T.Sequence[ActionLogEntry],
                           model_id_to_model: T.Mapping[int, Model]) -> str:
    """Make the table of actions, with links to their models.

    Args:
        model_id_to_model: Has the models that are not deleted, e.g. all of them.
    """
    def make_row(entry: ActionLogEntry) -> str:
        model = model_id_to_model.get(entry.model_id)
        model_html = (make_truncated_name_html(f"{entry.model_label} (deleted)") if model is None
                      else make_truncated_model_link_html(model.id, model.shown_label))
        submission = "" if entry.submission_id is None else f"#{entry.submission_id}"
        return (f"<tr><td>{format_utc_time(entry.time)}</td><td>{html.escape(entry.actor)}</td>"
                f"<td>{_ACTION_TEXTS[entry.action]}</td><td>{model_html}</td>"
                f'<td>{submission}</td><td class="breaks-anywhere">'
                f"{_make_action_details_html(entry.details)}</td></tr>")

    return make_table_html(["Time", "Who", "Action", "Model", "File", "Details"],
                           [make_row(e) for e in entries])
