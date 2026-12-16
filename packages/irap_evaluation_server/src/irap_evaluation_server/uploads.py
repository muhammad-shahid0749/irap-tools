"""Uploads of a prediction file, or of a .zip archive of the files of one model, one per split.
An upload is checked and planned as an update of the model (`archive.PlannedModelUpdate`), and
applied after the user confirms its changes, if any (`ModelUpdate.confirmations`).

An uploaded file is at `ModelArchive.make_upload_path`. It is removed only when the upload is
stored (`PlannedModelUpdate.consumed_paths`), so that a refused or cancelled upload can be tried
again, e.g. with another seed.
"""

import dataclasses as dc
import functools
import typing as T
import zipfile
import zlib
from pathlib import Path, PurePosixPath

import irap_evaluation as ie

from .archive import (
    ARCHIVE_SUFFIX,
    MODEL_FILE_FIELDS_RULE,
    ModelArchive,
    NewSubmission,
    PlannedModelUpdate,
    compute_file_sha256,
    describe_model_fields,
    get_differing_model_fields,
)
from .datasets import DatasetContext
from .header_fields import CHANGE_FIELDS, get_header_changes

#: The most bytes of an uploaded file, and of the files extracted from an uploaded archive, whose
#: parquet files hardly compress. As `request_body` of `/api/uploads` in deployment/Caddyfile.
MAX_UPLOAD_NUM_BYTES = 2 ** 30
#: `MAX_UPLOAD_NUM_BYTES` for messages.
MAX_UPLOAD_SIZE_TEXT = f"{MAX_UPLOAD_NUM_BYTES / 2**30:g} GiB"
_COPY_CHUNK_NUM_BYTES = 2 ** 20


def parse_seed(text: str) -> int | None:
    """Parse the seed that a user entered, None for a blank text.

    Raises:
        ValueError: If it is not an integer.
    """
    if not text.strip():
        return None
    try:
        return int(text)
    except ValueError:
        raise ValueError(f"The seed must be an integer, not {text.strip()!r}.") from None


def parse_optional_text(text: str) -> str | None:
    """Parse an optional text that a user entered, e.g. a description or a method display name
    with an upload, None for a blank text, which keeps the stored one."""
    return text.strip() or None


def is_archive_upload(uploaded_path: Path) -> bool:
    """Return whether an upload at `ModelArchive.make_upload_path` is a .zip archive."""
    return uploaded_path.name.endswith(ARCHIVE_SUFFIX)


def _find_method_model(archive: ModelArchive, header: ie.PredictionHeader) -> ie.ModelInfo | None:
    """Return the model of a stored file of the method of `header`, or None if it has none."""
    return next((s.model_info for s in archive.list_method_submissions(
        header.dataset, header.model.method_name)), None)


def _get_adopted_training_data(model: ie.ModelInfo, method_model: ie.ModelInfo | None
                               ) -> dict[str, tuple[str, ...]]:
    """Return the method's training data (`irap_evaluation.TRAINING_DATA_FIELDS`) that the model
    leaves unknown, e.g. data edited on the Method page that the files of new seeds do not state.

    Args:
        method_model: The model of a stored file of the method (`_find_method_model`), or None.
    """
    if method_model is None:
        return {}
    return {field: value for field in ie.TRAINING_DATA_FIELDS
            if getattr(model, field) is None
            and (value := getattr(method_model, field)) is not None}


def _get_rewritten_path(uploaded_path: Path) -> Path:
    """Return where `_prepare_file` writes an uploaded file with a replaced header."""
    return uploaded_path.with_name(f"{uploaded_path.name}.rewritten")


def _prepare_file(
    find_method_model: T.Callable[[ie.PredictionHeader], ie.ModelInfo | None],
    dataset_contexts: T.Mapping[str, DatasetContext],
    uploaded: ie.Predictions,
    uploaded_path: Path,
    *,
    header_edits: T.Mapping[str, T.Any],
    details: T.Mapping[str, T.Any],
    missing_segment_policy: ie.MissingSegmentPolicy,
) -> NewSubmission:
    """Check the contents of an uploaded prediction file, read from `uploaded_path`, and make
    its new submission. The dataset must be configured, and `DatasetContext.check_new_predictions`
    must accept the contents.

    If the header is edited, or the file leaves training data unknown that the stored files of
    the method state (`_get_adopted_training_data`), the file is copied with the changed fields
    to `_get_rewritten_path(uploaded_path)` (`irap_evaluation.copy_predictions_with_fields`), and
    the new submission is of that file. Its `header_changes` are the changed fields except the
    adopted training data, which is in its notes.

    Args:
        find_method_model: Returns the model of a stored file of the method of an edited
            header, e.g. `_find_method_model`, for `_get_adopted_training_data`.
        header_edits: Field name -> value (`irap_evaluation.replace_header_fields`), e.g. with
            the seed.
        details: The details of the upload in the action log, without the notes and the original
            header values.

    Raises:
        irap_evaluation.PredictionFormatError: See `DatasetContext.check_new_predictions`, or if
            the edited header or the adopted training data does not fit the file's, e.g. an
            adopted training split is an early stopping split of the file.
        ValueError: For a dataset that is not configured, and see
            `DatasetContext.check_new_predictions`.
    """
    header = ie.replace_header_fields(uploaded.header, **header_edits)
    if header.dataset not in dataset_contexts:
        raise ValueError(f"The predictions are of the dataset {header.dataset!r}, which is not"
                         f" configured. The configured datasets: {', '.join(dataset_contexts)}.")
    adopted = _get_adopted_training_data(header.model, find_method_model(header))
    new_header = ie.replace_header_fields(header, **adopted)
    # `ModelInfo` equality ignores the details, so the changes decide whether the file changes.
    changes = get_header_changes(uploaded.header, new_header)
    # Training data that the file leaves unknown is adopted without a confirmation, since the
    # method requires it (`irap_evaluation.check_method_models`). Its note records it.
    header_changes = {field: change for field, change in changes.items()
                      if not (field in adopted and change[0] is None)}
    predictions = dc.replace(uploaded, header=new_header) if changes else uploaded
    notes = dataset_contexts[header.dataset].check_new_predictions(predictions,
                                                                   missing_segment_policy)
    path = uploaded_path
    if changes:
        path = _get_rewritten_path(uploaded_path)
        path.unlink(missing_ok=True)  # E.g. left by a check that the server did not finish.
        ie.copy_predictions_with_fields(uploaded_path, path,
                                        {field: new for field, (_, new) in changes.items()})
        details = {**details, "uploaded_file_sha256": compute_file_sha256(uploaded_path),
                   **{f"original_{field}": old for field, (old, _) in header_changes.items()}}
    adoption_notes = [f"The file's {ie.get_model_field_name(field)} are unknown, so they are the"
                      f" method's: {', '.join(value) or 'none'}."
                      for field, value in adopted.items()]
    return NewSubmission.from_predictions(predictions, path, details=details,
                                          notes=[*notes, *adoption_notes],
                                          header_changes=header_changes)


def _is_macos_metadata(info: zipfile.ZipInfo) -> bool:
    """Return whether a member is metadata that macOS adds to archives (AppleDouble files)."""
    return (info.filename.startswith("__MACOSX/")
            or PurePosixPath(info.filename).name.startswith("._"))


def _list_archive_members(zip_file: zipfile.ZipFile, file_name: str) -> list[zipfile.ZipInfo]:
    members = [info for info in zip_file.infolist()
               if not info.is_dir() and not _is_macos_metadata(info)]
    if not members:
        raise ValueError(f"The archive {file_name} has no files.")
    if others := [m.filename for m in members if not m.filename.lower().endswith(".parquet")]:
        raise ValueError(f"The archive {file_name} may hold only prediction files (.parquet)."
                         f" Other files: {', '.join(others)}.")
    return members


def _check_same_model(new: NewSubmission, first: NewSubmission, first_member_name: str) -> None:
    """Check that two files of an archive are of one model, with the same `MODEL_FILE_FIELDS`.

    Raises:
        ValueError: If they are not.
    """
    def identify(s: NewSubmission) -> str:
        return f"{s.header.model.label} on {s.header.dataset}"

    if identify(new) != identify(first):
        raise ValueError(f"It is of the model {identify(new)}, but {first_member_name} is of"
                         f" {identify(first)}. An archive holds the files of one model.")
    if differing := get_differing_model_fields([new, first]):
        raise ValueError(f"It has the {describe_model_fields(new, differing)}, but"
                         f" {first_member_name} has the {describe_model_fields(first, differing)}."
                         f" {MODEL_FILE_FIELDS_RULE}")


#: The errors of reading a member of an archive that cannot be extracted, e.g. one that is
#: encrypted, corrupt, or compressed with an unsupported method.
_EXTRACTION_ERRORS = (zipfile.BadZipFile, RuntimeError, NotImplementedError, zlib.error, EOFError)


def _open_archive(uploaded_path: Path, file_name: str) -> zipfile.ZipFile:
    try:
        return zipfile.ZipFile(uploaded_path)
    except zipfile.BadZipFile as e:
        raise ValueError(f"{file_name} is not a .zip archive: {e}") from e


def _extract_archive_member(zip_file: zipfile.ZipFile, member: zipfile.ZipInfo, path: Path,
                            max_num_bytes: int) -> int:
    """Extract a member to `path`. Return its size.

    Raises:
        ValueError: If the member cannot be extracted, e.g. it is encrypted, corrupt, or
            compressed with an unsupported method, or it has more than `max_num_bytes`, e.g.
            a zip bomb.
    """
    num_bytes = 0
    try:
        with zip_file.open(member) as source, path.open("wb") as target:
            while chunk := source.read(_COPY_CHUNK_NUM_BYTES):
                num_bytes += len(chunk)
                if num_bytes > max_num_bytes:
                    raise ValueError(f"The files of the archive have more than"
                                     f" {MAX_UPLOAD_SIZE_TEXT}.")
                target.write(chunk)
    except _EXTRACTION_ERRORS as e:
        raise ValueError(f"It cannot be extracted: {e}") from e
    return num_bytes


def _prepare_archive(archive: ModelArchive, dataset_contexts: T.Mapping[str, DatasetContext],
                     uploaded_path: Path, *, file_name: str,
                     missing_segment_policy: ie.MissingSegmentPolicy,
                     header_edits: T.Mapping[str, T.Any], new_paths: list[Path]
                     ) -> list[NewSubmission]:
    """Extract and check the files of an uploaded .zip archive (see `plan_upload`).

    Args:
        header_edits: See `_prepare_file`, applied to all files.
        new_paths: Receives the paths of the extracted and rewritten files, which the caller
            removes.
    """
    prepared: list[NewSubmission] = []
    num_extracted_bytes = 0
    with _open_archive(uploaded_path, file_name) as zip_file:
        split_to_member_name: dict[str, str] = {}
        for member in _list_archive_members(zip_file, file_name):
            path = archive.make_upload_path(member.filename)
            new_paths += [path, _get_rewritten_path(path)]
            try:
                num_extracted_bytes += _extract_archive_member(
                    zip_file, member, path, MAX_UPLOAD_NUM_BYTES - num_extracted_bytes)
                uploaded = ie.read_predictions(path)
                split = uploaded.header.split
                if split in split_to_member_name:
                    raise ValueError(f"It is of the split {split!r}, like"
                                     f" {split_to_member_name[split]}. An archive holds one file"
                                     f" per split.")
                split_to_member_name[split] = member.filename
                new = _prepare_file(
                    functools.partial(_find_method_model, archive), dataset_contexts, uploaded,
                    path, header_edits=header_edits,
                    details={"file_name": file_name, "archive_member": member.filename},
                    missing_segment_policy=missing_segment_policy)
                if prepared:
                    _check_same_model(new, prepared[0], prepared[0].details["archive_member"])
                prepared.append(new)
            except ValueError as e:  # Also irap_evaluation.PredictionFormatError.
                raise ValueError(f"{member.filename}: {e}") from e
    return prepared


def read_upload_headers(uploaded_path: Path, *, file_name: str) -> list[ie.PredictionHeader]:
    """Read the headers of an uploaded prediction file or of the files of a .zip archive
    (`irap_evaluation.read_prediction_header`), without checking the files (see `plan_upload`),
    e.g. to show what the upload will set.

    Args:
        uploaded_path: At `archive.make_upload_path`.
        file_name: The name of the file on the uploader's computer, for messages.

    Raises:
        ValueError: If a header cannot be read (also irap_evaluation.PredictionFormatError), the
            archive is refused, or its files would have more than `MAX_UPLOAD_NUM_BYTES`. A
            message about a file of an archive starts with the file's name.
    """
    if not is_archive_upload(uploaded_path):
        return [ie.read_prediction_header(uploaded_path)]
    headers = []
    with _open_archive(uploaded_path, file_name) as zip_file:
        members = _list_archive_members(zip_file, file_name)
        # A member is read up to its size in the archive's directory, which bounds the reading.
        if sum(m.file_size for m in members) > MAX_UPLOAD_NUM_BYTES:
            raise ValueError(f"The files of the archive have more than {MAX_UPLOAD_SIZE_TEXT}.")
        for member in members:
            try:
                with zip_file.open(member) as file:
                    headers.append(ie.read_prediction_header(file))
            except _EXTRACTION_ERRORS as e:
                raise ValueError(f"{member.filename}: It cannot be extracted: {e}") from e
            except ValueError as e:  # Also irap_evaluation.PredictionFormatError.
                raise ValueError(f"{member.filename}: {e}") from e
    return headers


def plan_upload(
    archive: ModelArchive,
    dataset_contexts: T.Mapping[str, DatasetContext],
    uploaded_path: Path,
    *,
    file_name: str,
    missing_segment_policy: ie.MissingSegmentPolicy,
    seed: int | None = None,
    description: str | None = None,
    method_display_name: str | None = None,
    header_edits: T.Mapping[str, T.Any] | None = None,
) -> PlannedModelUpdate:
    """Check an uploaded prediction file or .zip archive and plan storing its files as
    submissions of their model (`ModelArchive.plan_model_update`).

    A file must be of a configured dataset, name splits of the dataset, predict attributes of its
    vocabulary with their iRAP codes, and be accepted by `irap_evaluation.select_evaluation_sets`.
    The files of an archive must also be of one model, with the same `archive.MODEL_FILE_FIELDS`,
    and of distinct splits, and all members but directories and macOS metadata must be .parquet
    files.

    A file that leaves its training splits or other training datasets unknown gets those of the
    stored files of its method, if they state them, e.g. after they were edited on the Method
    page. It is then rewritten, and its notes say so.

    Args:
        uploaded_path: At `archive.make_upload_path`. It is the plan's `consumed_paths`, which
            `PlannedModelUpdate.apply` removes if the upload is stored.
        file_name: The name of the file on the uploader's computer, for the action log, which
            also records the name of each file in an archive.
        missing_segment_policy: `scoring.ScoringSettings.missing_segment_policy`, so that the
            files that scoring would refuse are refused.
        seed: If not None, it replaces the seed in each header (`irap_evaluation.ModelInfo.seed`)
            and in `header_edits`, e.g. to add another model of a method, or to give a seed to
            files without one, which the archive requires (see `ModelArchive.plan_model_update`).
            The files are then rewritten, and the action log records the original seed and the
            hash of the uploaded file.
        description: The new description of the model, or None to keep it.
        method_display_name: The new display name of the method, or None to take it from the
            headers (see `ModelArchive.plan_model_update`). The files are not rewritten.
        header_edits: The fields of `header_fields.CHANGE_FIELDS` that the upload replaces in
            each file (`irap_evaluation.replace_header_fields`), e.g. from the header inputs of
            the upload form (`header_fields.parse_header_edits`). The files are rewritten if the
            resulting header differs from the uploaded one.

    Raises:
        irap_evaluation.PredictionFormatError: If an uploaded prediction file is not valid,
            names unknown splits, or its attributes or iRAP codes differ from the dataset's, or
            an edited header is invalid, e.g. with a blank dataset.
        ValueError: If a file or the archive is refused otherwise, or the update is refused (see
            `ModelArchive.plan_model_update`). A refused file of an archive, also an invalid
            one, raises a ValueError whose message starts with the file's name.
        TypeError: If `header_edits` has a field that is not among `CHANGE_FIELDS`.
    """
    header_edits = {**(header_edits or {}), **({} if seed is None else {"seed": seed})}
    if others := header_edits.keys() - CHANGE_FIELDS.keys():
        raise TypeError(f"An upload cannot change the header fields {sorted(others)}.")
    temporary_paths: list[Path] = []
    try:
        if is_archive_upload(uploaded_path):
            new_submissions = _prepare_archive(archive, dataset_contexts, uploaded_path,
                                               file_name=file_name,
                                               missing_segment_policy=missing_segment_policy,
                                               header_edits=header_edits,
                                               new_paths=temporary_paths)
        else:
            temporary_paths.append(_get_rewritten_path(uploaded_path))
            new_submissions = [_prepare_file(
                functools.partial(_find_method_model, archive), dataset_contexts,
                ie.read_predictions(uploaded_path), uploaded_path,
                header_edits=header_edits, details={"file_name": file_name},
                missing_segment_policy=missing_segment_policy)]
        update = archive.plan_model_update(new_submissions, action="upload",
                                           description=description,
                                           method_display_name=method_display_name)
    except BaseException:
        for path in temporary_paths:
            path.unlink(missing_ok=True)
        raise
    return PlannedModelUpdate(update, tuple(temporary_paths), consumed_paths=(uploaded_path,))
