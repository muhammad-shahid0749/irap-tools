"""The archive of models: their prediction files on disk, an SQLite index of them and an action
log.

A model (`Model`) is one model of a method on a dataset, e.g. one trained network, identified by
its dataset, method name and seed. Its submissions (`Submission`) are its prediction files, at most
one per split. A submission of a split that the model already has replaces the old one, which is
deleted. Deletion is permanent: deleting a submission removes its row and its file, and the score
cache deletes its scores at the next start of the server
(`scoring.ScoreStore.delete_scorings_of_deleted_submissions`).
Deleting a model removes it with all its submissions, and deleting a method removes all its models
on a dataset. The last submission of a model is deleted only with the model, so each model has a
submission. The action log keeps the actions on deleted models and submissions. Each action
records who did it, the name of an account that can write. The archive does not check
permissions, its callers do (`accounts.can_write`).

A method on a dataset can have a display name, which the pages show instead of the method name.
An update sets it, given with the update or from the files that have one
(`irap_evaluation.ModelInfo.method_display_name`), and it can be edited.

The training data of a method (`irap_evaluation.methods.TRAINING_DATA_FIELDS`), which all files of
its models share, can be edited too (`ModelArchive.set_method_training_data`). The headers of the
files are rewritten, so that the files stay the source of the training data, also in downloads.

The data directory holds:

- `archive.sqlite3`: the index of the models and submissions, the method display names, and the
  action log,
- `submissions/<id>/predictions.parquet`: the stored files, which are not modified until they are
  deleted, except by `_replace_stored_files`: in a migration (`_rename_datasets`), or an edit of
  the training data,
- `uploads/`: files that are not stored yet: uploaded files and .zip archives, the files
  extracted from archives or rewritten with another seed or the method's training data,
  ensembles, and the .zip archives of downloads while they are sent.
"""

import dataclasses as dc
import hashlib
import json
import logging
import math
import os
import re
import shutil
import sqlite3
import time
import typing as T
import uuid
import zipfile
from datetime import datetime
from pathlib import Path
from types import MappingProxyType

import irap_evaluation as ie

from .database import (
    Migration,
    NotFoundError,
    begin_write,
    connect,
    get_database_path,
    get_utc_now,
    initialize_schema,
)
from .header_fields import CHANGE_FIELDS

_logger = logging.getLogger(__name__)

#: The actions that add submissions: an upload, an ensemble of stored models (see `ensembles`),
#: or a baseline model (see `baseline_models`).
AddingActionKind = T.Literal["upload", "ensemble", "baseline"]
ADDING_ACTION_KINDS: tuple[str, ...] = T.get_args(AddingActionKind)
ActionKind = AddingActionKind | T.Literal[
    "delete", "delete_model", "edit_description", "edit_method_display_name",
    "edit_training_data"]

DATABASE_FILE_NAME = "archive.sqlite3"
#: The version of the database schema (`PRAGMA user_version`). A database of an older version is
#: migrated (`_MIGRATIONS`). Version 1 is the schema of commit c084f1a (2026-10-12), the first in
#: production. Version 5 has the same tables as version 4, with the datasets renamed.
SCHEMA_VERSION = 6


def _drop_score_cache(connection: sqlite3.Connection) -> None:
    """Migrate version 1 to 2: drop the score cache, which is now in its own database
    (`scoring.ScoreStore`), and its trigger, which would make deletions fail."""
    for statement in ["DROP TRIGGER IF EXISTS delete_submission_results",
                      "DROP TABLE IF EXISTS result_submissions",
                      "DROP TABLE IF EXISTS result_cache",
                      "DROP TABLE IF EXISTS submission_scores",
                      "DROP TABLE IF EXISTS submission_scorings",
                      "DROP TABLE IF EXISTS score_cache_version"]:
        connection.execute(statement)


def _replace_intersect_segments(connection: sqlite3.Connection) -> None:
    """Migrate version 2 to 3: replace 'intersect_segments' in the details of each ensemble
    action by 'segment_combination' and 'attribute_combination' (`ensembles.prepare_ensemble`).
    Ensembles of version 2 required the same attributes.

    Raises:
        KeyError: If an ensemble action has no 'intersect_segments'.
    """
    rows = connection.execute("SELECT id, details FROM actions WHERE action = 'ensemble'")
    for action_id, details_json in rows.fetchall():
        old_details = json.loads(details_json)
        if "intersect_segments" not in old_details:
            raise KeyError(f"The ensemble action {action_id} has no 'intersect_segments'.")
        combinations = {
            "segment_combination": "intersection" if old_details["intersect_segments"] else "same",
            "attribute_combination": "same"}
        # The combinations take the place of 'intersect_segments' in the action log.
        details = {}
        for key, value in old_details.items():
            details.update(combinations if key == "intersect_segments" else {key: value})
        connection.execute("UPDATE actions SET details = ? WHERE id = ?",
                           (json.dumps(details), action_id))


def _add_in_split_offsets(connection: sqlite3.Connection) -> None:
    """Migrate version 3 to 4: add the in-split offsets of the submissions
    (`irap_evaluation.PredictionHeader.in_split_offsets`), read from the headers of their files.
    A file stored by a server of version 3 can have them, since its irap_evaluation ignored
    unknown header fields.

    Raises:
        OSError: If a file cannot be read, e.g. since it is missing.
        irap_evaluation.PredictionFormatError: If the header of a file is invalid.
    """
    data_dir = get_database_path(connection).parent
    connection.execute("ALTER TABLE submissions ADD COLUMN in_split_offsets TEXT NOT NULL"
                       " DEFAULT '[]'")
    for (submission_id,) in connection.execute("SELECT id FROM submissions").fetchall():
        header = ie.read_prediction_header(_get_predictions_path(data_dir, submission_id))
        connection.execute("UPDATE submissions SET in_split_offsets = ? WHERE id = ?",
                           (json.dumps(list(header.in_split_offsets)), submission_id))


#: Old dataset name -> new name, which the migration from version 4 renames (`_rename_datasets`),
#: and so does that of the label reviews (`label_reviews`). The iRAP-Vietnam dataset of servers
#: of version 4 scored its files on the metadata build of 2026-10-09.
DATASET_RENAMES: T.Mapping[str, str] = {"vietnam": "iRAP-Vietnam-2026-10-09", "bh": "iRAP-BH"}


@dc.dataclass(frozen=True)
class _StoredFileReplacement:
    """Stored files replaced by `_replace_stored_files`, whose originals are in `backup_dir`.

    Attributes:
        undo: Puts the original files back, e.g. if the transaction does not commit.
    """

    undo: T.Callable[[], None]
    backup_dir: Path

    def remove_backup(self) -> None:
        """Remove the original files after the transaction has committed, if they need not be
        kept. A failure is logged, since the replacement is done."""
        try:
            shutil.rmtree(self.backup_dir)
        except OSError as e:
            _logger.warning("Could not remove the replaced files in %s: %s", self.backup_dir, e)


def _replace_stored_files(
        connection: sqlite3.Connection,
        submission_to_entry: T.Mapping[int, T.Mapping[str, T.Any]],
        copy_file: T.Callable[[Path, Path, T.Mapping[str, T.Any]], None], *, backup_prefix: str,
        manifest_name: str) -> _StoredFileReplacement:
    """Replace the stored files of submissions by changed copies and update their hashes, in a
    write transaction of `connection`, e.g. in a migration that changes the file headers.

    The original files are moved to `<backup_prefix>.<UTC time>.backup/<submission id>/` in the
    data directory, with the manifest `manifest_name`, which lists the entries of
    `submission_to_entry` with the submission ids and the old and new hashes.

    Args:
        submission_to_entry: Submission id -> what its change is, for `copy_file` and the
            manifest. Without submissions nothing is done.
        copy_file: Writes the changed copy of the file of a submission: `copy_file(path,
            copy_path, entry)`, e.g. with `irap_evaluation.copy_predictions_with_header`.

    Raises:
        OSError: If a file cannot be read or moved.
        Exception: What `copy_file` raises. The files are then put back.
    """
    data_dir = get_database_path(connection).parent
    backup_dir = data_dir / f"{backup_prefix}.{get_utc_now():%Y-%m-%dT%H%M%SZ}.backup"
    copies: list[Path] = []
    moved: list[tuple[Path, Path]] = []  # (stored path, backup path)
    is_backup_dir_created = False

    def undo() -> None:
        for path, backup_path in reversed(moved):
            os.replace(backup_path, path)
        for copy_path in copies:
            copy_path.unlink(missing_ok=True)
        if is_backup_dir_created:
            shutil.rmtree(backup_dir)

    try:
        manifest = []
        for submission_id, entry in submission_to_entry.items():
            path = _get_predictions_path(data_dir, submission_id)
            copy_path = path.with_name(path.name + ".replacing")
            copy_path.unlink(missing_ok=True)  # Left by an interrupted replacement.
            copies.append(copy_path)
            copy_file(path, copy_path, entry)
            file_sha256 = compute_file_sha256(copy_path)
            (old_file_sha256,) = connection.execute(
                "SELECT file_sha256 FROM submissions WHERE id = ?", (submission_id,)).fetchone()
            manifest.append({"submission_id": submission_id, **entry,
                             "old_file_sha256": old_file_sha256, "new_file_sha256": file_sha256})
            connection.execute("UPDATE submissions SET file_sha256 = ? WHERE id = ?",
                               (file_sha256, submission_id))
        if submission_to_entry:
            backup_dir.mkdir()
            is_backup_dir_created = True
            (backup_dir / manifest_name).write_text(json.dumps(manifest, indent=2),
                                                    encoding="utf-8")
        for submission_id, copy_path in zip(submission_to_entry, copies, strict=True):
            path = _get_predictions_path(data_dir, submission_id)
            backup_path = backup_dir / str(submission_id) / path.name
            backup_path.parent.mkdir()
            os.replace(path, backup_path)
            moved.append((path, backup_path))
            os.replace(copy_path, path)
    except BaseException:
        undo()
        raise
    return _StoredFileReplacement(undo, backup_dir)


def _rename_datasets(connection: sqlite3.Connection) -> T.Callable[[], None]:
    """Migrate version 4 to 5: rename the datasets of `DATASET_RENAMES` in the models, the
    method display names and the headers of the stored files.

    Each file of a renamed model is copied with the new dataset
    (`irap_evaluation.copy_predictions_with_fields`) by `_replace_stored_files`, which moves the
    original files to `submissions.v4.<UTC time>.backup/` with `renamed_datasets.json`. The action
    log is kept as it is.

    Returns:
        A function that puts the original files back, for a migration that does not commit.

    Raises:
        OSError: If a file cannot be read or moved.
        irap_evaluation.PredictionFormatError: If a file is invalid or its header has another
            dataset than its model.
    """
    placeholders = ", ".join("?" * len(DATASET_RENAMES))
    submission_to_entry = {
        submission_id: {"old_dataset": dataset, "new_dataset": DATASET_RENAMES[dataset]}
        for submission_id, dataset in connection.execute(
            f"SELECT s.id, m.dataset FROM submissions s JOIN models m ON m.id = s.model_id"
            f" WHERE m.dataset IN ({placeholders}) ORDER BY s.id", list(DATASET_RENAMES))}
    # Before the files are replaced, so that only the commit can fail after it.
    for old_name, new_name in DATASET_RENAMES.items():
        connection.execute("UPDATE models SET dataset = ? WHERE dataset = ?",
                           (new_name, old_name))
        connection.execute("UPDATE methods SET dataset = ? WHERE dataset = ?",
                           (new_name, old_name))

    def copy_file(path: Path, copy_path: Path, entry: T.Mapping[str, T.Any]) -> None:
        ie.copy_predictions_with_fields(path, copy_path, {"dataset": entry["new_dataset"]},
                                        expected={"dataset": entry["old_dataset"]})

    replacement = _replace_stored_files(
        connection, submission_to_entry, copy_file, backup_prefix="submissions.v4",
        manifest_name="renamed_datasets.json")
    if submission_to_entry:
        _logger.warning("Renamed the datasets of %d stored files. The original files are in %s.",
                        len(submission_to_entry), replacement.backup_dir)
    return replacement.undo


def _add_other_training_datasets(connection: sqlite3.Connection) -> None:
    """Migrate version 5 to 6: add the other training datasets of the submissions
    (`irap_evaluation.ModelInfo.other_training_datasets`), read from the headers of their files,
    NULL if unknown. A file stored by a server of version 5 can have them, since its
    irap_evaluation ignored unknown header fields.

    Raises:
        OSError: If a file cannot be read, e.g. since it is missing.
        irap_evaluation.PredictionFormatError: If the header of a file is invalid.
    """
    data_dir = get_database_path(connection).parent
    connection.execute("ALTER TABLE submissions ADD COLUMN other_training_datasets TEXT")
    for (submission_id,) in connection.execute("SELECT id FROM submissions").fetchall():
        header = ie.read_prediction_header(_get_predictions_path(data_dir, submission_id))
        connection.execute("UPDATE submissions SET other_training_datasets = ? WHERE id = ?",
                           (_to_optional_json(header.model.other_training_datasets),
                            submission_id))


#: Version v -> the migration from v to v + 1 (`database.initialize_schema`).
_MIGRATIONS: dict[int, Migration] = {1: _drop_score_cache, 2: _replace_intersect_segments,
                                     3: _add_in_split_offsets, 4: _rename_datasets,
                                     5: _add_other_training_datasets}

#: SQLite stores integers as signed 64-bit values.
_SQLITE_INTEGER_RANGE = range(-2**63, 2**63)

PREDICTIONS_SUFFIX = ".predictions.parquet"
ARCHIVE_SUFFIX = ".zip"
#: The names of `ModelArchive.make_upload_path`.
_UPLOAD_NAME_PATTERN = re.compile(
    rf"[0-9a-f]{{32}}({re.escape(PREDICTIONS_SUFFIX)}|{re.escape(ARCHIVE_SUFFIX)})")

#: AUTOINCREMENT ids of models and submissions are not reused after a deletion, so that the
#: action log, the details of ensembles and old links do not refer to new ones.
_SCHEMA = """
CREATE TABLE models (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset TEXT NOT NULL,
    method_name TEXT NOT NULL,
    seed INTEGER NOT NULL,
    description TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE UNIQUE INDEX model_identity ON models (dataset, method_name, seed);
-- The methods with a display name.
CREATE TABLE methods (
    dataset TEXT NOT NULL,
    method_name TEXT NOT NULL,
    display_name TEXT NOT NULL,
    PRIMARY KEY (dataset, method_name)
);
CREATE TABLE submissions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_id INTEGER NOT NULL REFERENCES models (id),
    split TEXT NOT NULL,
    file_sha256 TEXT NOT NULL,
    output_kind TEXT NOT NULL,
    context_offsets TEXT,
    training_splits TEXT,
    early_stopping_splits TEXT NOT NULL,
    num_segments INTEGER NOT NULL,
    num_attributes INTEGER NOT NULL,
    submitter TEXT NOT NULL,
    uploaded_at TEXT NOT NULL,
    -- Last and with a default, as the migration from version 3 adds it (`_add_in_split_offsets`).
    in_split_offsets TEXT NOT NULL DEFAULT '[]',
    -- NULL if unknown. Last, as the migration from version 5 adds it
    -- (`_add_other_training_datasets`).
    other_training_datasets TEXT
);
CREATE UNIQUE INDEX submission_split ON submissions (model_id, split);
-- Without foreign keys, since the actions outlive deleted models and submissions.
CREATE TABLE actions (
    id INTEGER PRIMARY KEY,
    time TEXT NOT NULL,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    model_id INTEGER NOT NULL,
    model_label TEXT NOT NULL,
    submission_id INTEGER,
    details TEXT NOT NULL
);
"""

_METHOD_JOIN = ("LEFT JOIN methods d ON d.dataset = m.dataset"
                " AND d.method_name = m.method_name")
_MODEL_QUERY = f"SELECT m.*, d.display_name AS method_display_name FROM models m {_METHOD_JOIN}"
_SUBMISSION_QUERY = ("SELECT s.*, m.dataset, m.method_name, m.seed, m.description, m.created_at,"
                     " d.display_name AS method_display_name"
                     f" FROM submissions s JOIN models m ON m.id = s.model_id {_METHOD_JOIN}")


@dc.dataclass(frozen=True)
class Model:
    """A stored model: one model of a method on a dataset (see the module docstring).

    Attributes:
        method_display_name: The display name of the method on the dataset, or None.
        description: Markdown about the model, e.g. how it was trained, whose first line
            summarizes it (`get_description_summary`).
        created_at: The time of its first submission, in UTC.
    """

    id: int
    dataset: str
    method_name: str
    method_display_name: str | None
    seed: int
    description: str
    created_at: datetime

    @property
    def label(self) -> str:
        """Identifies the model, e.g. in messages and file names."""
        return ie.format_model_label(self.method_name, self.seed)

    @property
    def shown_method_name(self) -> str:
        """The method display name, or the method name if there is none."""
        return self.method_display_name or self.method_name

    @property
    def shown_label(self) -> str:
        """The label shown on the pages: `label` with the method display name."""
        return ie.format_model_label(self.shown_method_name, self.seed)


@dc.dataclass(frozen=True)
class Submission:
    """A stored prediction file of a model on one split.

    The header fields are copies of the header of the file, so that listing does not read the
    files.

    Attributes:
        context_offsets, in_split_offsets: See `irap_evaluation.PredictionHeader`.
        training_splits, early_stopping_splits, other_training_datasets: See
            `irap_evaluation.ModelInfo`.
        submitter: The account name of the writer who uploaded it.
        uploaded_at: The time of the upload, in UTC.
    """

    id: int
    model: Model
    split: str
    file_sha256: str
    output_kind: ie.OutputKind
    context_offsets: tuple[int, ...] | None
    in_split_offsets: tuple[int, ...]
    training_splits: tuple[str, ...] | None
    early_stopping_splits: tuple[str, ...]
    other_training_datasets: tuple[str, ...] | None
    num_segments: int
    num_attributes: int
    submitter: str
    uploaded_at: datetime

    @property
    def dataset(self) -> str:
        return self.model.dataset

    @property
    def label(self) -> str:
        return self.model.label

    @property
    def shown_label(self) -> str:
        return self.model.shown_label

    @property
    def model_info(self) -> ie.ModelInfo:
        """The model of the header of the file, without its details."""
        return ie.ModelInfo(method_name=self.model.method_name,
                            training_splits=self.training_splits,
                            early_stopping_splits=self.early_stopping_splits, seed=self.model.seed,
                            other_training_datasets=self.other_training_datasets)


def list_submitters(submissions: T.Iterable[Submission]) -> list[str]:
    """List the distinct submitters of submissions, in the order of their first upload."""
    return list(dict.fromkeys(
        s.submitter for s in sorted(submissions, key=lambda s: s.uploaded_at)))


def get_method_description(models: T.Iterable[Model]) -> str:
    """Return the description of the model of a method with the lowest seed, or '' if there are
    no models. `ModelArchive.set_method_description` gives the models of a method the same one."""
    lowest_seed_model = min(models, key=lambda m: m.seed, default=None)
    return "" if lowest_seed_model is None else lowest_seed_model.description


def get_description_summary(description: str) -> str:
    """Return the first line of a description, which the tables show instead of the whole
    Markdown text."""
    return description.partition("\n")[0].rstrip()


def describe_description_change(label: str, old_description: str,
                                description: str) -> str | None:
    """Describe a change of the description of a model for the user to confirm, or return None
    if it replaces no other description. A description of several lines is shown by its first
    line and '…'."""
    if not old_description or description == old_description:
        return None

    def shorten(text: str) -> str:
        summary = get_description_summary(text)
        return summary if summary == text else f"{summary} …"

    return (f"Changes the description of {label} from {shorten(old_description)!r} to"
            f" {shorten(description)!r}.")


@dc.dataclass(frozen=True)
class ActionLogEntry:
    """An action on the archive.

    Attributes:
        time: In UTC.
        actor: The account name of the writer who did it.
        model_id: The model that it is on, which may have been deleted.
        model_label: The `Model.label` of the model, e.g. for a deleted one.
        submission_id: The submission that it is on, which may have been deleted, None for an
            action on the model.
        details: JSON-compatible details, e.g. the name of an uploaded file.
    """

    id: int
    time: datetime
    actor: str
    action: ActionKind
    model_id: int
    model_label: str
    submission_id: int | None
    details: T.Mapping[str, T.Any]


@dc.dataclass(frozen=True)
class NewSubmission:
    """A checked prediction file to store with `ModelArchive.apply_model_update`.

    It holds only what the index needs, so that the predictions of several files need not be in
    memory together.

    Attributes:
        file_path: The file, in `ModelArchive.uploads_dir`.
        details: The details of the action that adds it in the action log, e.g. the name of the
            uploaded file.
        notes: The notes of `DatasetContext.check_new_predictions`, which the action log
            records with the details (as 'notes').
        header_changes: The header fields that the upload changed, with their old and new
            values, e.g. for the confirmation dialog. Training data that the file leaves unknown
            and that is adopted from the method is not among them (see `uploads.plan_upload`).
    """

    header: ie.PredictionHeader
    output_kind: ie.OutputKind
    num_segments: int
    num_attributes: int
    file_path: Path
    details: T.Mapping[str, T.Any]
    notes: tuple[str, ...]
    header_changes: T.Mapping[str, tuple[T.Any, T.Any]] = MappingProxyType({})

    @classmethod
    def from_predictions(cls, predictions: ie.Predictions, file_path: Path, *,
                         details: T.Mapping[str, T.Any], notes: T.Sequence[str],
                         header_changes: T.Mapping[str, tuple[T.Any, T.Any]]
                         = MappingProxyType({})) -> T.Self:
        """Args:
            predictions: The contents of the file, e.g. from `irap_evaluation.read_predictions`.
            header_changes: See `NewSubmission.header_changes`.
        """
        return cls(header=predictions.header, output_kind=predictions.output_kind,
                   num_segments=predictions.num_segments,
                   num_attributes=len(predictions.attributes), file_path=file_path,
                   details=details, notes=tuple(notes), header_changes=header_changes)

    @property
    def split(self) -> str:
        return self.header.split

    @property
    def context_offsets(self) -> tuple[int, ...] | None:
        return self.header.context_offsets

    @property
    def in_split_offsets(self) -> tuple[int, ...]:
        return self.header.in_split_offsets

    @property
    def model_info(self) -> ie.ModelInfo:
        return self.header.model


#: The fields that the files of a model share: name -> the getter of a `Submission` or a
#: `NewSubmission`.
MODEL_FILE_FIELDS: T.Mapping[str, T.Callable[[Submission | NewSubmission], T.Any]] = {
    "output kind": lambda s: s.output_kind,
    "context offsets": lambda s: s.context_offsets,
    "in-split offsets": lambda s: s.in_split_offsets,
    **{ie.get_model_field_name(f): lambda s, f=f: getattr(s.model_info, f)
       for f in ie.TRAINING_DATA_FIELDS},
}
#: States that the files of a model share the `MODEL_FILE_FIELDS`, for messages.
MODEL_FILE_FIELDS_RULE = (f"The files of a model must have the same"
                          f" {', '.join(MODEL_FILE_FIELDS)}.")


def get_differing_model_fields(files: T.Iterable[Submission | NewSubmission]) -> list[str]:
    """Return the names of the `MODEL_FILE_FIELDS` in which the files differ."""
    files = list(files)
    return [name for name, get in MODEL_FILE_FIELDS.items() if len({get(f) for f in files}) > 1]


def get_download_file_name(submission: Submission) -> str:
    return ie.make_prediction_file_name(submission.model.method_name, submission.model.seed,
                                        submission.split)


def make_label_file_name(label: str, suffix: str, *,
                         max_bytes: int = ie.MAX_FILE_NAME_BYTES) -> str:
    """Make the name of a downloaded file from a label, e.g. of a model, with a long label cut
    like in `ie.make_prediction_file_name`, so that `suffix` is kept whole."""
    return ie.shorten_file_name(ie.to_valid_file_name(label), ie.to_valid_file_name(suffix),
                                max_bytes=max_bytes)


def describe_model_fields(file: Submission | NewSubmission, names: T.Iterable[str]) -> str:
    """Format the values of some `MODEL_FILE_FIELDS` of a file, e.g. those that differ."""
    return ", ".join(f"{name} {MODEL_FILE_FIELDS[name](file)}" for name in names)


@dc.dataclass(frozen=True)
class ModelUpdate:
    """New submissions of one model, e.g. of an upload or an ensemble, as planned on the state of
    the archive (`ModelArchive.plan_model_update`).

    `ModelArchive.apply_model_update` applies it if the archive has not changed since.

    Attributes:
        new_submissions: Of distinct splits and one model, the model of their headers, which has
            a seed.
        action: The action of each new submission in the action log.
        description: The new description of the model, or None to keep it.
        method_display_name: The new display name of the method, given with the update or that
            of the new submissions, or None to keep the method's.
        model: The model as planned, or None if the update creates it.
        old_method_display_name: The display name of the method as planned.
        replaced: Split -> the submission that a new one replaces, which is deleted.
        replaces_all_files: Whether the new submissions replace all files of the model, e.g.
            those of an ensemble, whose files are made of the same members.
        replaced_other_splits: Split -> a submission of another split, which the update deletes
            if it replaces all files of the model.
        source_submissions: The submissions that the new ones are made of, e.g. the members of
            an ensemble, which must still exist when the update is applied.
    """

    new_submissions: tuple[NewSubmission, ...]
    action: AddingActionKind
    description: str | None
    method_display_name: str | None
    model: Model | None
    old_method_display_name: str | None
    replaced: T.Mapping[str, Submission]
    replaces_all_files: bool
    replaced_other_splits: T.Mapping[str, Submission]
    source_submissions: tuple[Submission, ...]

    @property
    def dataset(self) -> str:
        return self.new_submissions[0].header.dataset

    @property
    def method_name(self) -> str:
        return self.new_submissions[0].header.model.method_name

    @property
    def seed(self) -> int:
        return self.new_submissions[0].header.model.seed

    @property
    def label(self) -> str:
        return ie.format_model_label(self.method_name, self.seed)

    @property
    def confirmations(self) -> list[str]:
        """The changes that the user confirms before the update is applied: replaced files, which
        are deleted, a description or a method display name that replaces another one, and the
        header fields that an upload changes (`NewSubmission.header_changes`)."""
        def describe(submission: Submission) -> str:
            return (f"prediction file #{submission.id} of {self.label}, uploaded"
                    f" {submission.uploaded_at:%Y-%m-%d %H:%M} UTC by {submission.submitter},"
                    f" with its scores")

        copy = "To keep a copy, download it first."
        items = []
        for split, submission in self.replaced.items():
            items.append(f"Replaces and permanently deletes the {split} {describe(submission)}."
                         f" {copy}")
        for split, submission in self.replaced_other_splits.items():
            items.append(f"Permanently deletes the {split} {describe(submission)}, since the new"
                         f" files replace all files of the model. {copy}")
        if (self.model is not None and self.description is not None
                and (change := describe_description_change(self.label, self.model.description,
                                                           self.description)) is not None):
            items.append(change)
        if (self.old_method_display_name is not None and self.method_display_name is not None
                and self.method_display_name != self.old_method_display_name):
            items.append(f"Changes the display name of the method {self.method_name!r} on"
                         f" {self.dataset} from {self.old_method_display_name!r} to"
                         f" {self.method_display_name!r}.")
        items += _describe_header_changes(self.new_submissions)
        return items


def _describe_header_changes(new_submissions: T.Sequence[NewSubmission]) -> list[str]:
    """Describe the header fields that the new submissions changed, for the user to confirm, one
    item per field. Its new value is the same in all files, since an upload edits all alike."""
    files = "file" if len(new_submissions) == 1 else "files"
    items = []
    for field in CHANGE_FIELDS.values():
        if changes := [s.header_changes[field.name] for s in new_submissions
                       if field.name in s.header_changes]:
            olds = " or ".join(dict.fromkeys(repr(field.describe(old)) for old, _ in changes))
            items.append(f"Changes the {field.label.lower()} of the uploaded {files} from {olds}"
                         f" to {field.describe(changes[0][1])!r}.")
    return items


def _get_method_display_name(headers: T.Iterable[ie.PredictionHeader]) -> str | None:
    """Return the method display name of the headers that have one, None if none has.

    Raises:
        ValueError: If they have different ones.
    """
    names = {n for h in headers if (n := h.model.method_display_name) is not None}
    if len(names) > 1:
        raise ValueError(f"The files have different method display names: {sorted(names)}.")
    return next(iter(names), None)


@dc.dataclass(frozen=True)
class PlannedModelUpdate:
    """A model update with the files that were made for it, e.g. the files of an ensemble or an
    upload rewritten with another seed (`ensembles.prepare_ensemble`, `uploads.plan_upload`).

    Attributes:
        temporary_paths: The files made for the update, which `discard` removes after the update
            is applied (`apply`) or dropped. Those of applied new submissions have been moved
            into the archive.
        consumed_paths: The input files of the update, e.g. an uploaded file, which `apply`
            removes after the update is stored. `discard` keeps them, so that a refused or
            cancelled update can be planned again.
    """

    update: ModelUpdate
    temporary_paths: tuple[Path, ...]
    consumed_paths: tuple[Path, ...] = ()

    @property
    def notes(self) -> list[str]:
        """The notes of the files (`NewSubmission.notes`), with their splits."""
        return [f"{new.header.split}: {note}" for new in self.update.new_submissions
                for note in new.notes]

    def apply(self, archive: "ModelArchive", *, submitter: str) -> list[Submission]:
        """Apply the update (`apply_planned_model_updates`)."""
        return apply_planned_model_updates(archive, [self], submitter=submitter)

    def discard(self) -> None:
        for path in self.temporary_paths:
            path.unlink(missing_ok=True)


def apply_planned_model_updates(archive: "ModelArchive", planned: T.Sequence[PlannedModelUpdate],
                                *, submitter: str) -> list[Submission]:
    """Apply planned updates together (`ModelArchive.apply_model_updates`) and discard them.
    Remove their consumed files if the updates are stored.

    Returns:
        The new submissions of all updates, in order.

    Raises:
        ValueError: See `ModelArchive.apply_model_updates`.
    """
    try:
        submissions = archive.apply_model_updates([p.update for p in planned],
                                                  submitter=submitter)
    finally:
        for p in planned:
            p.discard()
    for path in (path for p in planned for path in p.consumed_paths):  # Unless moved.
        path.unlink(missing_ok=True)
    return submissions


class _DryRunFinished(Exception):
    """Ends the transaction of a dry run of `ModelArchive._apply`, which rolls it back."""


def _get_submissions_dir(data_dir: Path) -> Path:
    return data_dir / "submissions"


def _get_predictions_path(data_dir: Path, submission_id: int) -> Path:
    """Return the path of the stored file of a submission (`ModelArchive.get_predictions_path`)."""
    return _get_submissions_dir(data_dir) / str(submission_id) / "predictions.parquet"


def compute_file_sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _to_optional_json(values: T.Sequence | None) -> str | None:
    return None if values is None else json.dumps(list(values))


#: The columns of the submissions of `irap_evaluation.TRAINING_DATA_FIELDS`, which are named as the
#: fields, in the order of `_to_training_data_columns`, for SQL.
_TRAINING_DATA_COLUMNS = ", ".join(ie.TRAINING_DATA_FIELDS)


def _to_training_data_columns(model: ie.ModelInfo) -> tuple[str | None, ...]:
    """Return the values of the `_TRAINING_DATA_COLUMNS`, in their order."""
    return tuple(_to_optional_json(getattr(model, f)) for f in ie.TRAINING_DATA_FIELDS)


def get_training_data_json(model: ie.ModelInfo) -> dict[str, list[str] | None]:
    """Return the `irap_evaluation.TRAINING_DATA_FIELDS` of a model as in its JSON object."""
    model_json = model.to_json_dict()
    return {f: model_json[f] for f in ie.TRAINING_DATA_FIELDS}


def _from_optional_json(text: str | None) -> tuple | None:
    return None if text is None else tuple(json.loads(text))


def _to_model(row: sqlite3.Row, id_column: str = "id") -> Model:
    return Model(id=row[id_column], dataset=row["dataset"], method_name=row["method_name"],
                 method_display_name=row["method_display_name"], seed=row["seed"],
                 description=row["description"],
                 created_at=datetime.fromisoformat(row["created_at"]))


def _to_submission(row: sqlite3.Row) -> Submission:
    """Convert a row of `_SUBMISSION_QUERY`."""
    model = _to_model(row, id_column="model_id")
    return Submission(
        id=row["id"], model=model, split=row["split"],
        file_sha256=row["file_sha256"], output_kind=row["output_kind"],
        context_offsets=_from_optional_json(row["context_offsets"]),
        in_split_offsets=tuple(json.loads(row["in_split_offsets"])),
        training_splits=_from_optional_json(row["training_splits"]),
        early_stopping_splits=tuple(json.loads(row["early_stopping_splits"])),
        other_training_datasets=_from_optional_json(row["other_training_datasets"]),
        num_segments=row["num_segments"], num_attributes=row["num_attributes"],
        submitter=row["submitter"], uploaded_at=datetime.fromisoformat(row["uploaded_at"]))


def _to_action_log_entry(row: sqlite3.Row) -> ActionLogEntry:
    return ActionLogEntry(id=row["id"], time=datetime.fromisoformat(row["time"]),
                          actor=row["actor"], action=row["action"], model_id=row["model_id"],
                          model_label=row["model_label"], submission_id=row["submission_id"],
                          details=json.loads(row["details"]))


def _check_actor(actor: str) -> str:
    """Strip the account name of who does an action.

    Raises:
        ValueError: If it is empty.
    """
    if not actor.strip():
        raise ValueError("The actor of an action must not be empty.")
    return actor.strip()


def _check_seed(seed: int | None) -> int:
    """Check the seed of a model in its file headers. Unlike `irap_evaluation`, the archive
    requires a seed also for the only model of a method, so that a method never has a model
    without a seed next to models with one (`irap_evaluation.check_method_models`), which could be
    given a seed only by storing its files again.

    Raises:
        ValueError: If `seed` is None or does not fit SQLite's INTEGER.
    """
    if seed is None:
        raise ValueError("The model has no seed. Enter one, e.g. 0 for the first model of the"
                         " method.")
    if seed not in _SQLITE_INTEGER_RANGE:
        raise ValueError(f"The seed {seed} does not fit a signed 64-bit integer.")
    return seed


def _get_model(connection: sqlite3.Connection, model_id: int) -> Model:
    row = connection.execute(f"{_MODEL_QUERY} WHERE m.id = ?", (model_id,)).fetchone()
    if row is None:
        raise NotFoundError(f"There is no model #{model_id}.")
    return _to_model(row)


def _find_model(connection: sqlite3.Connection, dataset: str, method_name: str,
                seed: int) -> Model | None:
    row = connection.execute(
        f"{_MODEL_QUERY} WHERE m.dataset = ? AND m.method_name = ? AND m.seed = ?",
        (dataset, method_name, seed)).fetchone()
    return None if row is None else _to_model(row)


def _get_method_models(connection: sqlite3.Connection, dataset: str,
                       method_name: str) -> list[Model]:
    rows = connection.execute(
        f"{_MODEL_QUERY} WHERE m.dataset = ? AND m.method_name = ? ORDER BY m.id",
        (dataset, method_name))
    if not (models := [_to_model(row) for row in rows]):
        raise NotFoundError(f"The method {method_name!r} has no models on {dataset}.")
    return models


def _get_submission(connection: sqlite3.Connection, submission_id: int) -> Submission:
    row = connection.execute(f"{_SUBMISSION_QUERY} WHERE s.id = ?", (submission_id,)).fetchone()
    if row is None:
        raise NotFoundError(f"There is no file #{submission_id}.")
    return _to_submission(row)


def _list_submissions(connection: sqlite3.Connection, where: str | None = None,
                      parameters: T.Sequence[T.Any] = ()) -> list[Submission]:
    """List the submissions, newest first, optionally only those that match an SQL condition."""
    where_clause = "" if where is None else f" WHERE {where}"
    rows = connection.execute(f"{_SUBMISSION_QUERY}{where_clause} ORDER BY s.id DESC",
                              parameters)
    return [_to_submission(row) for row in rows]


def _list_model_submissions(connection: sqlite3.Connection, model_id: int) -> list[Submission]:
    return _list_submissions(connection, "s.model_id = ?", (model_id,))


def _list_method_submissions(connection: sqlite3.Connection, dataset: str,
                             method_name: str) -> list[Submission]:
    return _list_submissions(connection, "m.dataset = ? AND m.method_name = ?",
                             (dataset, method_name))


def _log_action(connection: sqlite3.Connection, actor: str, action: ActionKind, model: Model,
                submission_id: int | None, details: T.Mapping[str, T.Any]) -> None:
    connection.execute(
        "INSERT INTO actions (time, actor, action, model_id, model_label, submission_id, details)"
        " VALUES (?, ?, ?, ?, ?, ?, ?)",
        (get_utc_now().isoformat(), actor, action, model.id, model.label, submission_id,
         json.dumps(details)))


def _delete_submission_row(connection: sqlite3.Connection, submission: Submission, actor: str,
                           details: T.Mapping[str, T.Any]) -> None:
    """Delete a submission from the index and log it."""
    connection.execute("DELETE FROM submissions WHERE id = ?", (submission.id,))
    _log_action(connection, actor, "delete", submission.model, submission.id,
                {"split": submission.split, **details})


def _delete_model_rows(connection: sqlite3.Connection, model: Model, actor: str,
                       details: T.Mapping[str, T.Any]) -> list[Submission]:
    """Delete a model and its submissions from the index, and the display name of its method if
    no other model of the method on the dataset remains, and log it. Return the deleted
    submissions."""
    submissions = _list_model_submissions(connection, model.id)
    for submission in submissions:
        _delete_submission_row(connection, submission, actor, {"by": "delete_model"})
    connection.execute("DELETE FROM models WHERE id = ?", (model.id,))
    connection.execute(
        "DELETE FROM methods WHERE dataset = ? AND method_name = ? AND NOT EXISTS"
        " (SELECT 1 FROM models WHERE dataset = ? AND method_name = ?)",
        (model.dataset, model.method_name, model.dataset, model.method_name))
    _log_action(connection, actor, "delete_model", model, None, details)
    return submissions


def _set_description(connection: sqlite3.Connection, model: Model, description: str,
                     actor: str) -> None:
    """Change the description of a model, if it differs, and log it."""
    if description != model.description:
        connection.execute("UPDATE models SET description = ? WHERE id = ?",
                           (description, model.id))
        _log_action(connection, actor, "edit_description", model, None,
                    {"old_description": model.description, "description": description})


def _read_method_display_name(connection: sqlite3.Connection, dataset: str,
                              method_name: str) -> str | None:
    row = connection.execute(
        "SELECT display_name FROM methods WHERE dataset = ? AND method_name = ?",
        (dataset, method_name)).fetchone()
    return None if row is None else row["display_name"]


def _set_method_display_name(connection: sqlite3.Connection, model: Model,
                             display_name: str | None, actor: str,
                             details: T.Mapping[str, T.Any]) -> None:
    """Set or, for None, clear the display name of the method of a model, if it differs, and
    log it on the model.

    Args:
        details: More details of the action, e.g. the action that it is part of ('by').
    """
    if display_name == model.method_display_name:
        return
    if display_name is None:
        connection.execute("DELETE FROM methods WHERE dataset = ? AND method_name = ?",
                           (model.dataset, model.method_name))
    else:
        connection.execute(
            "INSERT INTO methods (dataset, method_name, display_name) VALUES (?, ?, ?)"
            " ON CONFLICT (dataset, method_name)"
            " DO UPDATE SET display_name = excluded.display_name",
            (model.dataset, model.method_name, display_name))
    _log_action(connection, actor, "edit_method_display_name", model, None,
                {"old_display_name": model.method_display_name, "display_name": display_name,
                 **details})


def _delete_replaced_submissions(connection: sqlite3.Connection, model: Model,
                                 update: ModelUpdate, actor: str) -> None:
    """Delete the submissions that an update replaces from the index, as planned
    (`ModelUpdate.replaced` and `ModelUpdate.replaced_other_splits`), and log it.

    Raises:
        ValueError: If the submissions of the model have changed since the update was planned,
            e.g. by another user.
    """
    new_splits = {new.split for new in update.new_submissions}
    replaced = [s for s in _list_model_submissions(connection, model.id)
                if update.replaces_all_files or s.split in new_splits]
    planned = {**update.replaced, **update.replaced_other_splits}
    if {s.split: s.id for s in replaced} != {split: s.id for split, s in planned.items()}:
        raise ValueError(f"The files of {model.label} have changed, e.g. by another user."
                         f" Try again.")
    for submission in replaced:
        _delete_submission_row(connection, submission, actor, {"by": update.action})


def _check_model_invariant(connection: sqlite3.Connection, model_id: int) -> None:
    """Check that the submissions of a model have the same `MODEL_FILE_FIELDS`.

    Raises:
        ValueError: If they differ.
    """
    submissions = _list_model_submissions(connection, model_id)
    if differing := get_differing_model_fields(submissions):
        # Without the submission ids, which a dry run (`ModelArchive._apply`) rolls back.
        values = "; ".join(f"{s.split}: {describe_model_fields(s, differing)}"
                           for s in sorted(submissions, key=lambda s: s.split))
        raise ValueError(f"The files of the splits of {submissions[0].label} would differ in"
                         f" {', '.join(differing)}: {values}. {MODEL_FILE_FIELDS_RULE} To change"
                         f" them, replace all its files together, e.g. with a .zip archive, or"
                         f" delete the other files first.")


def _check_method_invariant(connection: sqlite3.Connection, dataset: str,
                            method_name: str) -> None:
    """Check that the models of a method can be averaged (`irap_evaluation.check_method_models`).
    Each model has a submission, which gives its splits.

    Raises:
        ValueError: If they cannot.
    """
    submissions = _list_method_submissions(connection, dataset, method_name)
    model_id_to_info = {s.model.id: s.model_info for s in submissions}  # Equal per model.
    try:
        ie.check_method_models(model_id_to_info.values())
    except ValueError as e:
        # Distinct per model (`models.model_identity`). Without the model ids, which a dry run
        # (`ModelArchive._apply`) rolls back.
        seeds = ", ".join(f"seed {seed}" for seed in sorted({s.model.seed for s in submissions}))
        raise ValueError(f"{e} Models on {dataset}: {seeds}.") from e


def _check_sources_exist(connection: sqlite3.Connection,
                         sources: T.Iterable[Submission]) -> None:
    """Check that the submissions that new ones are made of still exist
    (`ModelUpdate.source_submissions`).

    Raises:
        ValueError: If one does not.
    """
    for source in sources:
        if connection.execute("SELECT 1 FROM submissions WHERE id = ?",
                              (source.id,)).fetchone() is None:
            raise ValueError(f"The {source.split} file #{source.id} of {source.label}, which the"
                             f" new files are made of, has been replaced or deleted, e.g. by"
                             f" another user. Try again.")


class ModelArchive:
    """The archive in a data directory (see the module docstring), created on first use.

    Each operation opens its own database connection, so the archive can be used from several
    threads.

    A database of an older schema version is migrated (`database.initialize_schema`).

    Raises:
        ValueError: If the database cannot be migrated to `SCHEMA_VERSION`, or its tables differ
            from those of its version (see `database.initialize_schema`).
    """

    def __init__(self, data_dir: str | Path):
        self.data_dir = Path(data_dir)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.submissions_dir.mkdir(exist_ok=True)
        initialize_schema(self.database_path, _SCHEMA, SCHEMA_VERSION, "archive", _MIGRATIONS)

    @property
    def database_path(self) -> Path:
        return self.data_dir / DATABASE_FILE_NAME

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def submissions_dir(self) -> Path:
        return _get_submissions_dir(self.data_dir)

    def get_predictions_path(self, submission_id: int) -> Path:
        return _get_predictions_path(self.data_dir, submission_id)

    def _list_deleted_submission_dirs(self, connection: sqlite3.Connection) -> list[Path]:
        """List the directories in `submissions_dir` of the submissions that are deleted as
        `connection` sees the database, e.g. in the transaction of a deletion: those deleted in
        it and those whose removal failed before (`_remove_submission_dirs`).

        An id above the last one given out (`sqlite_sequence`) is skipped. Its directory has a
        file of an update that is being stored, or being moved back after its transaction
        failed (`_apply`), or that a crash left before COMMIT, which the next submission with
        that id overwrites.
        """
        row = connection.execute(
            "SELECT seq FROM sqlite_sequence WHERE name = 'submissions'").fetchone()
        if row is None:
            return []
        ids = {r[0] for r in connection.execute("SELECT id FROM submissions")}
        return [p for p in self.submissions_dir.iterdir()
                if p.name.isdigit() and int(p.name) <= row[0] and int(p.name) not in ids]

    @staticmethod
    def _remove_submission_dirs(paths: T.Iterable[Path]) -> None:
        """Remove the directories of deleted submissions, after the deletion is committed. A
        directory that cannot be removed, e.g. because its file is being read on Windows, is
        logged and removed by a later deletion."""
        for path in paths:
            try:
                shutil.rmtree(path)
            except OSError:  # The deletion is committed, so it is not refused.
                _logger.warning("Removing the files of the deleted submission #%s failed.",
                                path.name, exc_info=True)

    # Uploads ######################################################################################

    def make_upload_path(self, file_name: str) -> Path:
        """Make a new path in `uploads_dir` for an uploaded file: a .zip archive if `file_name`
        has that suffix, otherwise a prediction file.

        Args:
            file_name: The name of the file on the uploader's computer.
        """
        suffix = (ARCHIVE_SUFFIX if file_name.lower().endswith(ARCHIVE_SUFFIX)
                  else PREDICTIONS_SUFFIX)
        return self.uploads_dir / f"{uuid.uuid4().hex}{suffix}"

    def make_download_path(self, suffix: str) -> Path:
        """Make a new path in `uploads_dir` for a file that is prepared for a download, e.g. a
        coding table, which `remove_uploads` also removes. `get_upload_path` does not accept its
        name, so that a browser cannot pass it as an upload.

        Args:
            suffix: E.g. '.xlsx'.
        """
        return self.uploads_dir / f"download-{uuid.uuid4().hex}{suffix}"

    def get_upload_path(self, upload_name: str) -> Path | None:
        """Return the path of an upload by the name of its file, None if `make_upload_path` does
        not make such names, e.g. if a browser sent a name that points outside `uploads_dir`."""
        if _UPLOAD_NAME_PATTERN.fullmatch(upload_name) is None:
            return None
        return self.uploads_dir / upload_name

    def remove_uploads(self, *, older_than_s: float | None = None) -> int:
        """Remove the files in `uploads_dir`, e.g. those left when the server stopped, or those
        of abandoned uploads.

        Args:
            older_than_s: If not None, only the files last modified more than this many seconds
                ago are removed.

        Returns:
            The number of removed files.
        """
        max_mtime_s = math.inf if older_than_s is None else time.time() - older_than_s
        num_removed = 0
        for path in self.uploads_dir.iterdir():
            try:
                if path.is_file() and path.stat().st_mtime < max_mtime_s:
                    path.unlink()
                    num_removed += 1
            except FileNotFoundError:  # Removed by a concurrent call.
                pass
        return num_removed

    # Reading ######################################################################################

    def list_models(self) -> list[Model]:
        """List the models, newest first."""
        with connect(self.database_path) as connection:
            rows = connection.execute(f"{_MODEL_QUERY} ORDER BY m.id DESC")
            return [_to_model(row) for row in rows]

    def get_model(self, model_id: int) -> Model:
        """
        Raises:
            NotFoundError: If there is no such model, e.g. since it has been deleted.
        """
        with connect(self.database_path) as connection:
            return _get_model(connection, model_id)

    def list_submissions(self) -> list[Submission]:
        """List the submissions of all models, newest first."""
        with connect(self.database_path) as connection:
            return _list_submissions(connection)

    def list_model_submissions(self, model_id: int) -> list[Submission]:
        """List the submissions of a model, newest first."""
        with connect(self.database_path) as connection:
            return _list_model_submissions(connection, model_id)

    def get_submission(self, submission_id: int) -> Submission:
        """
        Raises:
            NotFoundError: If there is no such submission, e.g. since it has been deleted.
        """
        with connect(self.database_path) as connection:
            return _get_submission(connection, submission_id)

    def get_method_models(self, dataset: str, method_name: str) -> list[Model]:
        """Return the models of a method on a dataset, by id.

        Raises:
            NotFoundError: If the method has no models on the dataset, e.g. since they have been
                deleted.
        """
        with connect(self.database_path) as connection:
            return _get_method_models(connection, dataset, method_name)

    def list_method_submissions(self, dataset: str, method_name: str) -> list[Submission]:
        """List the submissions of the models of a method on a dataset, newest first."""
        with connect(self.database_path) as connection:
            return _list_method_submissions(connection, dataset, method_name)

    def list_actions(self, *, model_ids: T.Collection[int] | None = None) -> list[ActionLogEntry]:
        """List the actions, newest first, optionally only those on some models and their
        submissions."""
        query, parameters = "SELECT * FROM actions", ()
        if model_ids is not None:
            parameters = tuple(model_ids)
            query += f" WHERE model_id IN ({', '.join('?' * len(parameters))})"
        with connect(self.database_path) as connection:
            rows = connection.execute(query + " ORDER BY id DESC", parameters)
            return [_to_action_log_entry(row) for row in rows]

    # Model updates ################################################################################

    def get_inherited_method_display_name(
            self, headers: T.Sequence[ie.PredictionHeader]) -> str | None:
        """Return the method display name that an update with files of these headers sets when
        none is given (see `plan_model_update`): that of the headers, or else the method's.

        Args:
            headers: Of one method on a dataset, e.g. those of an upload.

        Raises:
            ValueError: If there are no headers, or they have different method display names.
        """
        if not headers:
            raise ValueError("At least one header is required.")
        if (display_name := _get_method_display_name(headers)) is not None:
            return display_name
        with connect(self.database_path) as connection:
            return _read_method_display_name(connection, headers[0].dataset,
                                             headers[0].model.method_name)

    def plan_model_update(self, new_submissions: T.Sequence[NewSubmission], *,
                          action: AddingActionKind, description: str | None,
                          method_display_name: str | None = None,
                          replaces_all_files: bool = False,
                          source_submissions: T.Sequence[Submission] = ()) -> ModelUpdate:
        """Plan storing new submissions of one model, the model of their headers.

        The update creates the model if it does not exist, e.g. after it was deleted, replaces
        the submissions of the same splits, which are deleted, and sets the method display name
        of the new submissions, if they have one. It is tried and rolled back, so that
        a refused update is refused before the user confirms it (`ModelUpdate.confirmations`).

        Args:
            description: The new description of the model, or None to keep it ('' for a new
                model).
            method_display_name: The new display name of the method, which is stripped, or None
                to take it from the headers. The files keep the display names of their headers.
            replaces_all_files: Whether the new submissions replace all files of the model, so
                that the submissions of other splits are deleted, e.g. for an ensemble, whose
                files are made of the same members.
            source_submissions: See `ModelUpdate.source_submissions`.

        Raises:
            ValueError: If there are no new submissions, they are of several models, have a
                split twice, `method_display_name` is blank, or it is None and they have
                different method display names, the model has no seed or one that does not fit
                SQLite's INTEGER, or the update is refused (see `apply_model_update`).
        """
        if not new_submissions:
            raise ValueError("At least one new submission is required.")
        headers = [new.header for new in new_submissions]
        first = headers[0]
        identities = {(h.dataset, h.model.method_name, h.model.seed) for h in headers}
        if len(identities) > 1:
            raise ValueError(f"The files are of several models: {sorted(map(str, identities))}.")
        splits = [h.split for h in headers]
        if len(set(splits)) < len(splits):
            raise ValueError(f"The files have a split twice: {splits}.")
        if method_display_name is None:
            method_display_name = _get_method_display_name(headers)
        elif not (method_display_name := method_display_name.strip()):
            raise ValueError("The method display name must not be blank.")
        seed = _check_seed(first.model.seed)
        with connect(self.database_path) as connection:
            model = _find_model(connection, first.dataset, first.model.method_name, seed)
            stored = {} if model is None else {
                s.split: s for s in _list_model_submissions(connection, model.id)}
            old_method_display_name = _read_method_display_name(connection, first.dataset,
                                                                first.model.method_name)
        update = ModelUpdate(
            new_submissions=tuple(new_submissions), action=action, description=description,
            method_display_name=method_display_name, model=model,
            old_method_display_name=old_method_display_name,
            replaced={s: stored[s] for s in splits if s in stored},
            replaces_all_files=replaces_all_files,
            replaced_other_splits=({s: a for s, a in stored.items() if s not in splits}
                                   if replaces_all_files else {}),
            source_submissions=tuple(source_submissions))
        try:
            self._apply([update], actor="dry run", is_dry_run=True)
        except _DryRunFinished:
            pass
        return update

    def apply_model_update(self, update: ModelUpdate, *, submitter: str) -> list[Submission]:
        """Store the new submissions of an update, moved from their `file_path`, delete the
        submissions that they replace, with their files, and log the actions:
        the action of each new submission (`ModelUpdate.action`), with the id of the submission
        that it replaces ('replaced_submission_id'), the deletion of each replaced submission,
        also of other splits (`ModelUpdate.replaced_other_splits`), and the changes of the
        description and the method display name, if any.

        Either all are stored or none. Files that are not stored stay at their `file_path`. A
        file of a replaced submission that cannot be removed after the update is stored, e.g.
        because it is being read on Windows, is logged and removed by a later deletion.

        Returns:
            The new submissions, in the order of `update.new_submissions`.

        Raises:
            ValueError: If `submitter` is empty, the model, its method display name, the
                submission of a split, or a source submission has changed since the update was
                planned, the submissions of the model would differ (see `_check_model_invariant`),
                or the models of the method could not be averaged (see `_check_method_invariant`).
        """
        return self.apply_model_updates([update], submitter=submitter)

    def apply_model_updates(self, updates: T.Sequence[ModelUpdate], *,
                            submitter: str) -> list[Submission]:
        """Apply updates of distinct models like `apply_model_update`, in one transaction, so
        that either all are stored or none, e.g. the models of the baselines
        (`baseline_models`). Each was planned alone (`plan_model_update`).

        Returns:
            The new submissions of all updates, in order.

        Raises:
            ValueError: If two updates are of the same model, and see `apply_model_update`.
        """
        identities = [(u.dataset, u.method_name, u.seed) for u in updates]
        if len(set(identities)) < len(identities):
            raise ValueError(f"The updates must be of distinct models: {identities}.")
        return self._apply(updates, _check_actor(submitter), is_dry_run=False)

    def _apply(self, updates: T.Sequence[ModelUpdate], actor: str,
               is_dry_run: bool) -> list[Submission]:
        """Apply updates (`apply_model_updates`), or, for a dry run, do their checks and
        writes in a transaction that is rolled back, without moving the files. A dry run ends
        with `_DryRunFinished`."""
        # Before the transaction, which locks the database.
        update_file_sha256s = [
            [""] * len(update.new_submissions) if is_dry_run
            else [compute_file_sha256(new.file_path) for new in update.new_submissions]
            for update in updates]
        new_submissions = [new for update in updates for new in update.new_submissions]
        moved_paths: list[tuple[Path, Path]] = []  # (target, source)
        try:
            with begin_write(self.database_path) as connection:
                submission_ids, models = [], []
                for update, file_sha256s in zip(updates, update_file_sha256s, strict=True):
                    _check_sources_exist(connection, update.source_submissions)
                    model = self._update_model(connection, update, actor)
                    self._update_method_display_name(connection, model, update, actor)
                    _delete_replaced_submissions(connection, model, update, actor)
                    submission_ids += [
                        self._insert_submission(connection, model, new, file_sha256, update,
                                                actor)
                        for new, file_sha256 in zip(update.new_submissions, file_sha256s,
                                                    strict=True)]
                    models.append(model)
                for model in models:
                    _check_model_invariant(connection, model.id)
                for dataset, method_name in dict.fromkeys(
                        (m.dataset, m.method_name) for m in models):
                    _check_method_invariant(connection, dataset, method_name)
                if is_dry_run:
                    raise _DryRunFinished()
                for new, submission_id in zip(new_submissions, submission_ids, strict=True):
                    target_path = self.get_predictions_path(submission_id)
                    # A directory left by a crash between the move and COMMIT is overwritten.
                    target_path.parent.mkdir(exist_ok=True)
                    os.replace(new.file_path, target_path)
                    moved_paths.append((target_path, new.file_path))
                submissions = [_get_submission(connection, i) for i in submission_ids]
                deleted_dirs = self._list_deleted_submission_dirs(connection)
        except BaseException:
            # The transaction is rolled back, also if COMMIT failed.
            for target_path, source_path in reversed(moved_paths):
                os.replace(target_path, source_path)
            raise
        self._remove_submission_dirs(deleted_dirs)
        return submissions

    @staticmethod
    def _update_model(connection: sqlite3.Connection, update: ModelUpdate, actor: str) -> Model:
        """Check that the model is as planned, and create or describe it.

        Raises:
            ValueError: If the model has changed since the update was planned.
        """
        model = _find_model(connection, update.dataset, update.method_name, update.seed)
        if model != update.model:
            raise ValueError(f"The model {update.label} has changed since the files were checked,"
                             f" e.g. by another user. Try again.")
        description = None if update.description is None else update.description.strip()
        if model is None:
            cursor = connection.execute(
                "INSERT INTO models (dataset, method_name, seed, description, created_at)"
                " VALUES (?, ?, ?, ?, ?)",
                (update.dataset, update.method_name, update.seed, description or "",
                 get_utc_now().isoformat()))
            return _get_model(connection, cursor.lastrowid)
        if description is not None:
            _set_description(connection, model, description, actor)
        return _get_model(connection, model.id)

    @staticmethod
    def _update_method_display_name(connection: sqlite3.Connection, model: Model,
                                    update: ModelUpdate, actor: str) -> None:
        """Check that the method display name is as planned, and set the one of the new
        submissions, if any.

        Raises:
            ValueError: If the method display name has changed since the update was planned.
        """
        if model.method_display_name != update.old_method_display_name:
            raise ValueError(f"The display name of the method {model.method_name!r} has changed"
                             f" since the files were checked, e.g. by another user. Try again.")
        if (display_name := update.method_display_name) is not None:
            _set_method_display_name(connection, model, display_name, actor,
                                     {"by": update.action})

    @staticmethod
    def _insert_submission(connection: sqlite3.Connection, model: Model, new: NewSubmission,
                           file_sha256: str, update: ModelUpdate, actor: str) -> int:
        """Insert a new submission and log it, with the id of the submission that it replaces
        (`ModelUpdate.replaced`), if any. Return its id."""
        header = new.header
        replaced = update.replaced.get(header.split)
        cursor = connection.execute(
            f"INSERT INTO submissions (model_id, split, file_sha256, output_kind, context_offsets,"
            f" in_split_offsets, {_TRAINING_DATA_COLUMNS}, num_segments, num_attributes,"
            f" submitter, uploaded_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (model.id, header.split, file_sha256, new.output_kind,
             _to_optional_json(header.context_offsets), json.dumps(list(header.in_split_offsets)),
             *_to_training_data_columns(header.model), new.num_segments, new.num_attributes,
             actor, get_utc_now().isoformat()))
        details = {**new.details, "notes": list(new.notes)}
        if replaced is not None:
            details["replaced_submission_id"] = replaced.id
        _log_action(connection, actor, update.action, model, cursor.lastrowid, details)
        return cursor.lastrowid

    # Other changes ################################################################################

    def delete_submission(self, submission_id: int, *, actor: str) -> Submission:
        """Delete a submission permanently, with its file, and log it.
        Return it as it was.

        Raises:
            NotFoundError: If there is no such submission, e.g. since another user deleted it.
            ValueError: If `actor` is empty, or it is the last submission of its model, which is
                deleted with `delete_model` instead.
        """
        actor = _check_actor(actor)
        with begin_write(self.database_path) as connection:
            submission = _get_submission(connection, submission_id)
            if [s.id for s in _list_model_submissions(connection, submission.model.id)] == [
                    submission_id]:
                raise ValueError(f"File #{submission_id} is the last file of {submission.label}."
                                 f" Delete the model instead.")
            _delete_submission_row(connection, submission, actor, {})
            deleted_dirs = self._list_deleted_submission_dirs(connection)
        self._remove_submission_dirs(deleted_dirs)
        return submission

    def delete_model(self, model_id: int, *, actor: str) -> list[Submission]:
        """Delete a model permanently, with all its submissions and their files, and log it.
        Also delete the display name of its method if no other model of the method on the
        dataset remains. Return the deleted submissions.

        Raises:
            NotFoundError: If there is no such model, e.g. since another user deleted it.
            ValueError: If `actor` is empty.
        """
        actor = _check_actor(actor)
        with begin_write(self.database_path) as connection:
            model = _get_model(connection, model_id)
            submissions = _delete_model_rows(connection, model, actor, {})
            deleted_dirs = self._list_deleted_submission_dirs(connection)
        self._remove_submission_dirs(deleted_dirs)
        return submissions

    def delete_method(self, dataset: str, method_name: str, *, actor: str) -> list[Submission]:
        """Delete all models of a method on a dataset permanently, as `delete_model` does, with
        their display name. Return the deleted submissions.

        Raises:
            NotFoundError: If the method has no models on the dataset, e.g. since another user
                deleted them.
            ValueError: If `actor` is empty.
        """
        actor = _check_actor(actor)
        with begin_write(self.database_path) as connection:
            submissions = []
            for model in _get_method_models(connection, dataset, method_name):
                submissions += _delete_model_rows(connection, model, actor,
                                                  {"by": "delete_method"})
            deleted_dirs = self._list_deleted_submission_dirs(connection)
        self._remove_submission_dirs(deleted_dirs)
        return submissions

    def write_model_predictions_zip(self, model_id: int, target: T.BinaryIO) -> None:
        """Write a .zip archive of the files of a model, which an upload accepts as the files of
        one model.

        Raises:
            NotFoundError: If there is no such model.
        """
        with connect(self.database_path) as connection:
            _get_model(connection, model_id)
            submissions = _list_model_submissions(connection, model_id)
        with zipfile.ZipFile(target, "w", zipfile.ZIP_STORED) as zip_file:
            for submission in sorted(submissions, key=lambda s: s.split):
                zip_file.write(self.get_predictions_path(submission.id),
                               get_download_file_name(submission))

    def set_model_description(self, model_id: int, description: str, *, actor: str) -> Model:
        """Change the description of a model and log it.

        Raises:
            NotFoundError: If there is no such model.
            ValueError: If `actor` is empty, or the description is unchanged.
        """
        actor = _check_actor(actor)
        description = description.strip()
        with begin_write(self.database_path) as connection:
            model = _get_model(connection, model_id)
            if description == model.description:
                raise ValueError("The description is unchanged.")
            _set_description(connection, model, description, actor)
            return _get_model(connection, model_id)

    def set_method_description(self, dataset: str, method_name: str, description: str, *,
                               actor: str) -> list[Model]:
        """Change the description of each model of a method on a dataset to the same one, and
        log it on each changed model.

        Returns:
            The models of the method, with the new description, by id.

        Raises:
            NotFoundError: If the method has no models on the dataset.
            ValueError: If `actor` is empty, or all models already have the description.
        """
        actor = _check_actor(actor)
        description = description.strip()
        with begin_write(self.database_path) as connection:
            models = _get_method_models(connection, dataset, method_name)
            if all(m.description == description for m in models):
                raise ValueError("The description is unchanged.")
            for model in models:
                _set_description(connection, model, description, actor)
            return _get_method_models(connection, dataset, method_name)

    def set_method_display_name(self, dataset: str, method_name: str, display_name: str | None,
                                *, actor: str) -> list[Model]:
        """Change the display name of a method on a dataset, which all its models share, and
        log it on its first model (the lowest id), since the action log is of models.

        Args:
            display_name: The new display name, None or blank to clear it.

        Returns:
            The models of the method, with the new display name, by id.

        Raises:
            NotFoundError: If the method has no models on the dataset.
            ValueError: If `actor` is empty, or the display name is unchanged.
        """
        actor = _check_actor(actor)
        display_name = (display_name or "").strip() or None
        with begin_write(self.database_path) as connection:
            models = _get_method_models(connection, dataset, method_name)
            if display_name == models[0].method_display_name:
                raise ValueError("The display name is unchanged.")
            _set_method_display_name(connection, models[0], display_name, actor, {})
            return _get_method_models(connection, dataset, method_name)

    def set_method_training_data(self, dataset: str, method_name: str, *,
                                 training_splits: T.Sequence[str] | None,
                                 early_stopping_splits: T.Sequence[str],
                                 other_training_datasets: T.Sequence[str] | None,
                                 actor: str) -> list[Submission]:
        """Change the training data of a method on a dataset (see `irap_evaluation.ModelInfo`)
        in the headers of all files of its models and in the index, and log it on each model.

        The files are rewritten (`irap_evaluation.copy_predictions_with_fields`), which changes
        their hashes. Their scores stay valid, since the predictions do not change.

        Returns:
            The submissions of the method, newest first.

        Raises:
            NotFoundError: If the method has no models on the dataset.
            ValueError: If `actor` is empty, or the training data is unchanged.
            irap_evaluation.PredictionFormatError: If the training data is invalid, e.g. has a
                split both as a training and an early stopping split, or the other training
                datasets contain `dataset`. The split names are not checked against the dataset's
                (see `irap_evaluation.check_split_names`).
        """
        actor = _check_actor(actor)
        replacement = None
        try:
            with begin_write(self.database_path) as connection:
                models = _get_method_models(connection, dataset, method_name)
                submissions = _list_method_submissions(connection, dataset, method_name)
                old_info = submissions[0].model_info
                # Validates and sorts the training data.
                new_info = dc.replace(old_info, training_splits=training_splits,
                                      early_stopping_splits=early_stopping_splits,
                                      other_training_datasets=other_training_datasets)
                ie.PredictionHeader(dataset, submissions[0].split, new_info)
                # Only the training data differs.
                if new_info == old_info:
                    raise ValueError("The training data is unchanged.")
                old_data, new_data = map(get_training_data_json, (old_info, new_info))
                replacement = _replace_stored_files(
                    connection, {s.id: new_data for s in submissions},
                    ie.copy_predictions_with_fields,
                    backup_prefix="submissions.training_data", manifest_name="training_data.json")
                set_columns = ", ".join(f"{f} = ?" for f in ie.TRAINING_DATA_FIELDS)
                connection.executemany(
                    f"UPDATE submissions SET {set_columns} WHERE id = ?",
                    [(*_to_training_data_columns(new_info), s.id) for s in submissions])
                _check_method_invariant(connection, dataset, method_name)
                for model in models:
                    _log_action(connection, actor, "edit_training_data", model, None,
                                {**{f"old_{k}": v for k, v in old_data.items()}, **new_data})
                new_submissions = _list_method_submissions(connection, dataset, method_name)
        except BaseException:
            if replacement is not None:
                replacement.undo()
            raise
        replacement.remove_backup()
        return new_submissions
