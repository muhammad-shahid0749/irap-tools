"""The fields of a prediction file's header that an upload can edit (`HEADER_FIELDS`) or change
(`CHANGE_FIELDS`, also the seed), with their labels and the texts of their inputs."""

import dataclasses as dc
import json
import typing as T

import irap_evaluation as ie

#: The text of an input for an unknown value (None), e.g. of training splits.
UNKNOWN_TEXT = "unknown"
#: The text of an input for no values, e.g. no training splits.
NONE_TEXT = "none"


def _format_list(values: T.Sequence[T.Any] | None) -> str:
    return UNKNOWN_TEXT if values is None else ", ".join(map(str, values))


def _parse_names(text: str) -> tuple[str, ...] | None:
    """Parse comma-separated names: None for `UNKNOWN_TEXT`, () for `NONE_TEXT` or blank."""
    if (stripped := text.strip()).lower() == UNKNOWN_TEXT:
        return None
    if stripped.lower() == NONE_TEXT:
        return ()
    return tuple(part.strip() for part in stripped.split(",") if part.strip())


def _parse_offsets(text: str) -> tuple[int, ...] | None:
    """Parse comma-separated offsets like `_parse_names`.

    Raises:
        ValueError: If an offset is not an integer.
    """
    parts = _parse_names(text)
    try:
        return None if parts is None else tuple(map(int, parts))
    except ValueError:
        raise ValueError(f"The offsets must be integers, not {text.strip()!r}.") from None


def _format_details(details: T.Mapping[str, T.Any] | None) -> str:
    return "" if details is None else json.dumps(details, ensure_ascii=False, indent=2)


def _reject_json_constant(value: str) -> T.NoReturn:
    raise ValueError(f"Invalid JSON constant {value!r}.")


def _parse_details(text: str) -> dict[str, T.Any] | None:
    """Parse a JSON object: None for blank, 'null' or `NONE_TEXT`.

    Raises:
        ValueError: If the text is not a JSON object, or has NaN or infinity.
    """
    if (stripped := text.strip()).lower() in ("", "null", NONE_TEXT):
        return None
    try:
        details = json.loads(stripped, parse_constant=_reject_json_constant)
    except ValueError as e:
        raise ValueError(f"The details must be a JSON object: {e}") from None
    if not isinstance(details, dict):
        raise ValueError("The details must be a JSON object.")  # noqa: TRY004
    return details


@dc.dataclass(frozen=True)
class HeaderField:
    """A field of `irap_evaluation.PredictionHeader` or of its model
    (`irap_evaluation.get_header_field`).

    Attributes:
        format: Formats a value as the text of the field's input.
        parse: Parses the text of the field's input. `irap_evaluation.replace_header_fields`
            refuses an invalid value, e.g. unknown early stopping splits.
        is_json: Whether the value is a JSON object, edited in a multiline input.
    """

    name: str
    label: str
    format: T.Callable[[T.Any], str] = str
    parse: T.Callable[[str], T.Any] = str.strip
    is_json: bool = False

    def get(self, header: ie.PredictionHeader) -> T.Any:
        return ie.get_header_field(header, self.name)

    def describe(self, value: T.Any) -> str:
        """Describe a value in a message, e.g. a confirmation."""
        if self.is_json and value is not None:
            return json.dumps(value, ensure_ascii=False, sort_keys=True)
        return self.format(value) or NONE_TEXT


#: The fields that an upload can edit, in the order of their inputs.
HEADER_FIELDS = {f.name: f for f in [
    HeaderField("dataset", "Dataset"),
    HeaderField("context_offsets", "Context offsets", _format_list, _parse_offsets),
    HeaderField("in_split_offsets", "In-split offsets", _format_list, _parse_offsets),
    HeaderField("method_name", "Method name"),
    *(HeaderField(f, ie.get_model_field_name(f).capitalize(), _format_list, _parse_names)
      for f in ie.TRAINING_DATA_FIELDS),
    HeaderField("details", "Details", _format_details, _parse_details, is_json=True),
]}

#: The fields that an upload can change: `HEADER_FIELDS`, and the seed, which the upload form has
#: an input of its own for.
CHANGE_FIELDS = {**HEADER_FIELDS, "seed": HeaderField(
    "seed", "Seed", lambda seed: "" if seed is None else str(seed))}


def format_header_texts(headers: T.Sequence[ie.PredictionHeader]
                        ) -> tuple[dict[str, str], frozenset[str]]:
    """Format the texts of the inputs of `HEADER_FIELDS` from the headers of an upload, and
    return the fields whose values differ among the headers of an archive. The text of such a
    field is blank, since `parse_header_edits` keeps each file's value of an unedited field."""
    differing = frozenset(
        f.name for f in HEADER_FIELDS.values()
        if len({f.format(f.get(h)) for h in headers}) > 1)
    texts = {f.name: "" if f.name in differing else f.format(f.get(headers[0]))
             for f in HEADER_FIELDS.values()}
    return texts, differing


def parse_header_edits(texts: T.Mapping[str, str],
                       initial_texts: T.Mapping[str, str]) -> dict[str, T.Any]:
    """Parse the texts of the inputs of `HEADER_FIELDS` that differ from the initial ones, e.g.
    of `format_header_texts`, into the values to edit (`irap_evaluation.replace_header_fields`).

    Args:
        texts: Field name -> text.
        initial_texts: Field name -> the text before the user edited it.

    Raises:
        ValueError: If an edited text cannot be parsed, e.g. offsets that are not integers.
    """
    # A field without an initial text, since the headers were not read, is edited if not blank.
    return {name: HEADER_FIELDS[name].parse(text) for name, text in texts.items()
            if text != initial_texts.get(name, "")}


def get_header_changes(old: ie.PredictionHeader, new: ie.PredictionHeader
                       ) -> dict[str, tuple[T.Any, T.Any]]:
    """Return the `CHANGE_FIELDS` that differ, with their old and new values. The method
    display name is not compared, since an upload does not write it into the file."""
    return {f.name: (old_value, new_value) for f in CHANGE_FIELDS.values()
            if (old_value := f.get(old)) != (new_value := f.get(new))}
