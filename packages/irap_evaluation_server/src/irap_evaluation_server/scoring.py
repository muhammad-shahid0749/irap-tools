"""Scores of the submissions, computed with irap_evaluation and cached in a database
(`ScoreStore`).

A submission is scored once on all its evaluation sets and all scored attributes
(`SubmissionScoring`), and again only when its scoring is out of date. The scoring also stores
the metrics of the submission in each bootstrap resample of road sequences (`resample_result`).
The scores of the methods (`method_scores`) are computed from these when they are shown, also
over a subset of the attributes.

Scorings carry fingerprints of what they depend on: the scoring settings and code
(`ScoringSettings.fingerprint`), and the evaluation sets
(`irap_evaluation.EvaluationSet.fingerprint`). A scoring whose fingerprints differ from the current
ones is out of date.

`scoring_worker` computes the scores in the background.
"""

import dataclasses as dc
import functools
import hashlib
import json
import logging
import sqlite3
import typing as T
from datetime import datetime
from pathlib import Path

import irap_evaluation as ie
import numpy as np
from irap_data.attrs import get_attrs_to_include
from irap_data.metadata import IGNORE_LABEL_INDEX, ClassVocabulary
from irap_evaluation.reports.evaluation_report import to_json_dict

from .archive import DATABASE_FILE_NAME as ARCHIVE_DATABASE_FILE_NAME
from .archive import ModelArchive, Submission, get_training_data_json
from .database import NotFoundError, begin_write, connect, get_utc_now, initialize_schema
from .datasets import DatasetContext

_logger = logging.getLogger(__name__)

#: 'scored': the scores are stored (none for a split without labels, see
#: `SubmissionScoring.notes`).
#: 'failed': the file cannot be scored, e.g. it has no evaluation set with labels. It is scored
#: again only when the settings or the evaluation sets change.
#: 'error': an unexpected error, e.g. a missing file. It is scored again at the next start.
ScoringStatus = T.Literal["scored", "failed", "error"]

#: The attribute aggregates that are scored in addition to the defaults of irap_evaluation
#: (`irap_evaluation.get_default_metric_names`), e.g. for result tables. The `_lp` versions are
#: over the classes that are labeled or predicted, for comparison with earlier results.
ADDED_AGGREGATE_METRIC_NAMES = ("amF1_lp", "amP_lp", "amR_lp", "aMRP90_lp", "amF1_supp100",
                                "totnc_{R>0}", "aminR", "aECE")


def get_scored_metric_names(output_kind: ie.OutputKind) -> tuple[str, ...]:
    """Return the metrics that are scored for predictions of an output kind: the defaults of
    irap_evaluation and those of `ADDED_AGGREGATE_METRIC_NAMES` that the kind has, with the
    per-attribute value of each aggregate."""
    added = [n for n in ADDED_AGGREGATE_METRIC_NAMES if ie.can_compute_metric(n, output_kind)]
    return ie.add_per_attribute_metric_names((*ie.get_default_metric_names(output_kind), *added))


#: The attribute aggregates that are scored (`get_scored_metric_names`), amF1 first. Hard
#: predictions lack those of predicted distributions.
AGGREGATE_METRIC_NAMES = tuple(n for n in get_scored_metric_names("probs")
                               if ie.parse_metric_name(n).is_attribute_aggregate)
#: The metrics whose resampled values are stored (`resample_result`): `AGGREGATE_METRIC_NAMES`
#: and their per-attribute values, from which the aggregates over a subset of the attributes are
#: computed.
RESAMPLED_METRIC_NAMES = ie.add_per_attribute_metric_names(AGGREGATE_METRIC_NAMES)

#: The file of the score cache in the data directory, apart from the archive, so that a migration
#: of the archive does not copy it to its backup.
DATABASE_FILE_NAME = "scores.sqlite3"
#: The version of the tables of the score cache (`_SCHEMA`, `PRAGMA user_version`). A cache of
#: another version, e.g. of an older server, is created again, and the files are scored again,
#: since the cache is computed from the files (`ScoreStore`). Version 5: the class reports have
#: `auroc` and `informedness`, which the Analysis page shows.
SCORE_CACHE_VERSION = 5

_SCHEMA = """
CREATE TABLE submission_scorings (
    submission_id INTEGER PRIMARY KEY,
    status TEXT NOT NULL,
    message TEXT NOT NULL,
    notes TEXT NOT NULL,
    model_compatible_set TEXT,
    settings_fingerprint TEXT NOT NULL,
    evaluation_sets_fingerprint TEXT NOT NULL,
    scored_at TEXT NOT NULL
);
CREATE TABLE submission_scores (
    submission_id INTEGER NOT NULL REFERENCES submission_scorings (submission_id)
        ON DELETE CASCADE,
    evaluation_set TEXT NOT NULL,
    context_offsets TEXT NOT NULL,
    in_split_offsets TEXT NOT NULL,
    evaluation_set_fingerprint TEXT NOT NULL,
    attributes TEXT NOT NULL,
    metrics TEXT NOT NULL,
    num_invalid TEXT NOT NULL,
    missing_attributes TEXT NOT NULL,
    missing_segment_ids TEXT NOT NULL,
    report TEXT NOT NULL,
    -- `resamples_to_bytes` of `resample_result`.
    resamples BLOB NOT NULL,
    PRIMARY KEY (submission_id, evaluation_set)
);
"""


def compute_json_sha256(value: T.Any) -> str:
    """Compute the SHA-256 of a JSON-compatible value, independent of the order of dict keys,
    e.g. for a fingerprint or a cache key."""
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


# Settings and scoring #############################################################################

@dc.dataclass(frozen=True)
class ScoringSettings:
    """How the server scores submissions and computes intervals: the defaults of
    `irap-eval evaluate`, but with more metrics (`get_scored_metric_names`), with 1000 bootstrap
    resamples, and with the attribute predictions of missing attributes and missing segments
    counted as invalid, so that all models are scored on the same attributes and segments, also
    files of an older metadata build.

    Attributes:
        max_block_length_m: The maximum length of the sequence blocks that the bootstrap resamples
            (`irap_evaluation.evaluate_predictions`).
    """

    null_policy: ie.NullPolicy = "first_class"
    missing_attribute_policy: ie.MissingAttributePolicy = "invalid"
    missing_segment_policy: ie.MissingSegmentPolicy = "invalid"
    num_resamples: int = 1000
    confidence: float = 0.95
    bootstrap_seed: int = 0
    max_block_length_m: float = ie.DEFAULT_MAX_BLOCK_LENGTH_M

    @functools.cached_property
    def fingerprint(self) -> str:
        """A SHA-256 of the settings, of what they select from the libraries, e.g. the scored
        metrics, and of the output of the scoring code (`compute_scoring_code_fingerprint`), so
        that a library update that changes them makes stored scorings out of date. The scored
        attributes are those of the evaluation sets, which their fingerprints cover."""
        return compute_json_sha256({
            **dc.asdict(self),
            "metric_names": {kind: list(get_scored_metric_names(kind))
                             for kind in T.get_args(ie.OutputKind)},
            "scoring_code": compute_scoring_code_fingerprint(self)})


SCORING_SETTINGS = ScoringSettings()


def score_predictions(predictions: ie.Predictions, evaluation_set: ie.EvaluationSet,
                      settings: ScoringSettings) -> ie.EvaluationResult:
    """Score predictions on the metrics of their output kind (`get_scored_metric_names`) and
    the attributes of `irap_evaluation.select_evaluated_attributes`."""
    return ie.evaluate_predictions(
        predictions, evaluation_set, null_policy=settings.null_policy,
        missing_attribute_policy=settings.missing_attribute_policy,
        missing_segment_policy=settings.missing_segment_policy,
        metric_names=get_scored_metric_names(predictions.output_kind),
        max_block_length_m=settings.max_block_length_m)


def resample_result(result: ie.EvaluationResult,
                    settings: ScoringSettings) -> ie.MetricValues[np.ndarray]:
    """Compute the metrics of `RESAMPLED_METRIC_NAMES` that a result has in each bootstrap
    resample (`irap_evaluation.resample_model_metrics`): (num_resamples,) float32 arrays, which
    are half the size of float64 ones and precise enough for intervals and differences."""
    names = [n for n in RESAMPLED_METRIC_NAMES if n in result.metrics.names]
    return metric_values_to_float32(ie.resample_model_metrics(
        result, names, num_resamples=settings.num_resamples, seed=settings.bootstrap_seed))


def metric_values_to_float32(values: ie.MetricValues[np.ndarray]) -> ie.MetricValues[np.ndarray]:
    """Convert resampled values to float32, in which they are stored (`resample_result`)."""
    return ie.map_metric_values(lambda v: v.astype(np.float32), values)


def _make_code_probe_predictions(
        evaluation_set: ie.EvaluationSet) -> tuple[ie.Predictions, ie.Predictions]:
    """Make random probabilistic and hard predictions of a method for the segments of
    `evaluation_set` (`compute_scoring_code_fingerprint`). Those of the last attribute are always
    its first class, for which some metrics are special cases, e.g. MCC."""
    rng = np.random.default_rng(0)
    header = ie.PredictionHeader(
        dataset=evaluation_set.dataset, split=evaluation_set.split,
        model=ie.ModelInfo("probe", training_splits=(), early_stopping_splits=(), seed=0,
                           other_training_datasets=()),
        context_offsets=evaluation_set.context_offsets,
        in_split_offsets=evaluation_set.in_split_offsets)
    attribute_to_irap_codes = evaluation_set.vocabulary.attribute_to_irap_codes
    attribute_to_logits = {a: 3 * rng.normal(size=(evaluation_set.num_segments, len(codes)))
                           for a, codes in attribute_to_irap_codes.items()}
    *_, last_logits = attribute_to_logits.values()
    last_logits[:, 0] = last_logits.max(1) + 1
    probabilistic = ie.Predictions.from_logits(
        header, attribute_to_irap_codes, evaluation_set.segment_ids, attribute_to_logits)
    hard = ie.Predictions.from_class_indices(header, attribute_to_irap_codes,
                                             evaluation_set.segment_ids,
                                             ie.to_class_indices(probabilistic))
    return probabilistic, hard


@functools.cache
def compute_scoring_code_fingerprint(settings: ScoringSettings) -> str:
    """Compute a SHA-256 of the scores and resampled values (`resample_result`, with 20
    resamples) of random predictions on a small synthetic evaluation set, which changes if the
    code of scoring or resampling, e.g. of irap_evaluation or of NumPy's random generator, gives
    other values.

    The values are rounded to 9 significant digits, so that rounding differences, e.g. of
    another number of threads, do not change it. If they did, the scorings would only be scored
    again.
    """
    rng = np.random.default_rng(0)
    attributes = get_attrs_to_include()[:3]
    num_sequences, sequence_length = 6, 4
    segment_ids = tuple(f"{i:03d}" for i in range(num_sequences * sequence_length))
    vocabulary = ClassVocabulary({a: {f"{a} {code}": code for code in (1, 2, 3)}
                                  for a in attributes})
    class_indices = {a: rng.integers(0, 3, len(segment_ids)) for a in attributes}
    class_indices[attributes[1]][::5] = IGNORE_LABEL_INDEX
    evaluation_set = ie.EvaluationSet(
        dataset="probe", split="val", name=ie.REFERENCE_SET_NAME, context_offsets=(0,),
        in_split_offsets=(), vocabulary=vocabulary, segment_ids=segment_ids,
        class_indices=class_indices,
        # Segments of 500 m, e.g. two blocks per sequence of 2 km for blocks of at most 1 km.
        segment_placement=ie.SegmentPlacement(
            sequence_ids=tuple(f"sequence{i // sequence_length}"
                               for i in range(len(segment_ids))),
            sequence_piece_indices=np.zeros(len(segment_ids), dtype=np.int64),
            sequence_piece_positions_m=np.tile(500.0 * np.arange(sequence_length) + 250.0,
                                               num_sequences),
            sequence_piece_lengths_m=np.full(len(segment_ids), 500.0 * sequence_length)))
    probe_settings = dc.replace(settings, num_resamples=20)
    outputs = []
    for predictions in _make_code_probe_predictions(evaluation_set):
        result = score_predictions(predictions, evaluation_set, probe_settings)
        outputs += [result.metrics, resample_result(result, probe_settings)]
    return compute_json_sha256([
        dc.asdict(ie.map_metric_values(
            lambda v: np.char.mod("%.9g", np.asarray(v, dtype=np.float64)).tolist(), values))
        for values in outputs])


def _combine_evaluation_set_fingerprints(evaluation_sets: T.Iterable[ie.EvaluationSet]) -> str:
    return compute_json_sha256([s.fingerprint for s in evaluation_sets])


def get_evaluation_sets_fingerprint(context: DatasetContext, split: str,
                                    context_offsets: T.Sequence[int] | None,
                                    in_split_offsets: T.Sequence[int]) -> str:
    """Compute a SHA-256 of the fingerprints of the evaluation sets that a submission can be
    scored on (see `DatasetContext.get_submission_evaluation_sets`).

    Raises:
        ValueError: See `DatasetContext.get_submission_evaluation_sets`.
    """
    return _combine_evaluation_set_fingerprints(context.get_submission_evaluation_sets(
        split, context_offsets, in_split_offsets).values())


# Cached values ####################################################################################

@dc.dataclass(frozen=True)
class EvaluationSetScores:
    """The scores of a submission on one of its evaluation sets, over all scored attributes.

    Attributes:
        evaluation_set: The name of the set (`datasets.EVALUATION_SET_NAMES`).
        context_offsets, in_split_offsets: The offsets that select the segments of the set
            (`irap_evaluation.EvaluationSet`).
        evaluation_set_fingerprint: See `irap_evaluation.EvaluationSet.fingerprint`.
        attributes: The scored attributes, in the order of the result.
        metrics: The scored metrics (`get_scored_metric_names`), which include the per-attribute
            value of each attribute aggregate.
        num_invalid: Attribute -> the number of labeled segments with an invalid prediction,
            including those of missing attributes.
        missing_attributes: See `irap_evaluation.EvaluationResult.missing_attributes`.
        missing_segment_ids: See `irap_evaluation.EvaluationResult.missing_segment_ids`.
    """

    evaluation_set: str
    context_offsets: tuple[int, ...]
    in_split_offsets: tuple[int, ...]
    evaluation_set_fingerprint: str
    attributes: tuple[str, ...]
    metrics: ie.MetricValues[float]
    num_invalid: T.Mapping[str, int]
    missing_attributes: tuple[str, ...]
    missing_segment_ids: tuple[str, ...]

    @classmethod
    def from_result(cls, result: ie.EvaluationResult) -> T.Self:
        evaluation_set = result.evaluation_set
        return cls(evaluation_set=evaluation_set.name,
                   context_offsets=evaluation_set.context_offsets,
                   in_split_offsets=evaluation_set.in_split_offsets,
                   evaluation_set_fingerprint=evaluation_set.fingerprint,
                   attributes=result.attributes, metrics=result.metrics,
                   num_invalid=dict(result.num_invalid),
                   missing_attributes=result.missing_attributes,
                   missing_segment_ids=result.missing_segment_ids)


@dc.dataclass(frozen=True)
class SubmissionScoring:
    """The outcome of scoring a submission.

    Attributes:
        message: Why the scoring failed, empty if it did not.
        notes: The notes of `irap_evaluation.select_evaluation_sets`, e.g. why a set is left out.
        model_compatible_set: The name of the evaluation set whose scores are those on the
            model-compatible set (`irap_evaluation.EvaluationSetSelection
            .model_compatible_set_name`), e.g. 'reference' if the context offsets and in-split
            offsets select its segments. None if there are none.
        settings_fingerprint: `ScoringSettings.fingerprint` of the settings it was scored with.
        evaluation_sets_fingerprint: `get_evaluation_sets_fingerprint` when it was scored.
        evaluation_set_scores: The scores on each evaluation set, empty unless 'scored'.
    """

    submission_id: int
    status: ScoringStatus
    message: str
    notes: tuple[str, ...]
    model_compatible_set: str | None
    settings_fingerprint: str
    evaluation_sets_fingerprint: str
    scored_at: datetime
    evaluation_set_scores: tuple[EvaluationSetScores, ...] = ()

    def get_scores(self, evaluation_set: str) -> EvaluationSetScores | None:
        """Return the scores on the evaluation set with this name, None if it is not scored on
        it. The scores on the model-compatible set (`irap_evaluation.MODEL_COMPATIBLE_SET_NAME`)
        are those of `model_compatible_set`, so they can be of a shared set."""
        name = (self.model_compatible_set if evaluation_set == ie.MODEL_COMPATIBLE_SET_NAME
                else evaluation_set)
        return next((s for s in self.evaluation_set_scores if s.evaluation_set == name), None)


def make_unscored_scoring(submission_id: int, status: T.Literal["failed", "error"],
                          message: str, settings: ScoringSettings,
                          evaluation_sets_fingerprint: str = "") -> SubmissionScoring:
    return SubmissionScoring(submission_id=submission_id, status=status, message=message,
                             notes=(), model_compatible_set=None,
                             settings_fingerprint=settings.fingerprint,
                             evaluation_sets_fingerprint=evaluation_sets_fingerprint,
                             scored_at=get_utc_now())


def metric_values_to_json(values: ie.MetricValues[float]) -> str:
    """Encode metric values as the JSON of the cache, which keeps NaN and infinite values,
    unlike standard JSON and `evaluation_report.to_json_dict`."""
    return json.dumps(dc.asdict(values))


def metric_values_from_json(text: str) -> ie.MetricValues[float]:
    """Decode the JSON of `metric_values_to_json`."""
    values = json.loads(text)
    return ie.MetricValues(aggregates=values["aggregates"], per_attribute=values["per_attribute"])


def resamples_to_bytes(resamples: ie.MetricValues[np.ndarray]) -> bytes:
    """Encode resampled values (`resample_result`) as a line of JSON with the metric names and
    attributes, followed by the (K, B) little-endian float32 values in their order."""
    names = {"aggregates": list(resamples.aggregates),
             "per_attribute": {n: list(a) for n, a in resamples.per_attribute.items()}}
    return (json.dumps(names).encode() + b"\n"
            + np.stack(list(resamples.iterate_values())).astype("<f4").tobytes())


def resamples_from_bytes(data: bytes) -> ie.MetricValues[np.ndarray]:
    """Decode `resamples_to_bytes` to read-only float32 arrays."""
    header, values_data = data.split(b"\n", 1)
    names = json.loads(header)
    num_values = len(names["aggregates"]) + sum(len(a) for a in names["per_attribute"].values())
    values = iter(np.frombuffer(values_data, dtype="<f4").reshape(num_values, -1))
    return ie.MetricValues(
        aggregates={n: next(values) for n in names["aggregates"]},
        per_attribute={n: {a: next(values) for a in attributes}
                       for n, attributes in names["per_attribute"].items()})


def _to_evaluation_set_scores(row: sqlite3.Row) -> EvaluationSetScores:
    return EvaluationSetScores(
        evaluation_set=row["evaluation_set"],
        context_offsets=tuple(json.loads(row["context_offsets"])),
        in_split_offsets=tuple(json.loads(row["in_split_offsets"])),
        evaluation_set_fingerprint=row["evaluation_set_fingerprint"],
        attributes=tuple(json.loads(row["attributes"])),
        metrics=metric_values_from_json(row["metrics"]),
        num_invalid=json.loads(row["num_invalid"]),
        missing_attributes=tuple(json.loads(row["missing_attributes"])),
        missing_segment_ids=tuple(json.loads(row["missing_segment_ids"])))


def _to_scoring(row: sqlite3.Row,
                evaluation_set_scores: T.Iterable[EvaluationSetScores]) -> SubmissionScoring:
    return SubmissionScoring(
        submission_id=row["submission_id"], status=row["status"], message=row["message"],
        notes=tuple(json.loads(row["notes"])), model_compatible_set=row["model_compatible_set"],
        settings_fingerprint=row["settings_fingerprint"],
        evaluation_sets_fingerprint=row["evaluation_sets_fingerprint"],
        scored_at=datetime.fromisoformat(row["scored_at"]),
        evaluation_set_scores=tuple(evaluation_set_scores))


#: The columns of `submission_scores` except the large report.
_SCORES_COLUMNS = ("submission_id, evaluation_set, context_offsets, in_split_offsets,"
                   " evaluation_set_fingerprint, attributes, metrics, num_invalid,"
                   " missing_attributes, missing_segment_ids")


class ScoreStore:
    """The cached scores of the submissions of the archive in a data directory, in their own
    database (`DATABASE_FILE_NAME`).

    A cache of another version than `SCORE_CACHE_VERSION` is created again, so that
    `scoring_worker.ScoringWorker.update_all_submissions` scores all files again.

    The scorings of deleted submissions stay until `delete_scorings_of_deleted_submissions` at
    the next start of the server, since a foreign key cannot refer to the archive database. They
    are not read, since submission ids are not reused.

    Raises:
        ValueError: If the tables of the cache differ from those of its version
            (`database.check_schema`), e.g. since `_SCHEMA` was changed without a new version.
    """

    def __init__(self, data_dir: Path):
        self.database_path = data_dir / DATABASE_FILE_NAME
        self.archive_database_path = data_dir / ARCHIVE_DATABASE_FILE_NAME
        if self.database_path.exists():
            # Reading the version also rolls back an unfinished write, whose journal file would
            # otherwise be applied to the new database.
            with connect(self.database_path) as connection:
                version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version != SCORE_CACHE_VERSION:
                self.database_path.unlink()
                _logger.warning("The score cache %s was of version %d, so it is created again"
                                " with version %d, and all files are scored again.",
                                self.database_path, version, SCORE_CACHE_VERSION)
        initialize_schema(self.database_path, _SCHEMA, SCORE_CACHE_VERSION, "score cache", {})

    def delete_scorings_of_deleted_submissions(self) -> None:
        """Delete the scorings of the submissions that are no longer in the archive, with their
        scores. One statement reads the archive and deletes, so a submission that is added
        meanwhile keeps its scoring."""
        with connect(self.database_path) as connection:
            connection.execute("ATTACH DATABASE ? AS archive", (str(self.archive_database_path),))
            connection.execute("DELETE FROM submission_scorings WHERE submission_id NOT IN"
                               " (SELECT id FROM archive.submissions)")

    def get_scorings(self, submission_ids: T.Iterable[int]) -> dict[int, SubmissionScoring]:
        """Return submission id -> its stored scoring, for those of `submission_ids` that have
        one."""
        where = "WHERE submission_id IN (SELECT value FROM json_each(?))"
        parameters = (json.dumps(list(submission_ids)),)
        with connect(self.database_path) as connection:
            # One read transaction, so that a scoring and its scores are of the same write.
            connection.execute("BEGIN")
            submission_id_to_scores: dict[int, list[EvaluationSetScores]] = {}
            for row in connection.execute(
                    f"SELECT {_SCORES_COLUMNS} FROM submission_scores {where}"
                    f" ORDER BY submission_id, evaluation_set DESC", parameters):
                submission_id_to_scores.setdefault(row["submission_id"], []).append(
                    _to_evaluation_set_scores(row))
            submission_id_to_scoring = {
                row["submission_id"]: _to_scoring(
                    row, submission_id_to_scores.get(row["submission_id"], ()))
                for row in connection.execute(f"SELECT * FROM submission_scorings {where}",
                                              parameters)}
            connection.execute("COMMIT")
            return submission_id_to_scoring

    def get_scoring(self, submission_id: int) -> SubmissionScoring | None:
        return self.get_scorings([submission_id]).get(submission_id)

    def set_scoring(self, scoring: SubmissionScoring,
                    reports: T.Mapping[str, T.Mapping[str, T.Any]],
                    resamples: T.Mapping[str, ie.MetricValues[np.ndarray]]) -> None:
        """Store a scoring, replacing the previous one of the submission.

        Args:
            reports: Evaluation set name -> its `evaluation_report.to_json_dict` document, for
                each of `scoring.evaluation_set_scores`.
            resamples: Evaluation set name -> its resampled values (`resample_result`), the same.
        """
        set_names = {s.evaluation_set for s in scoring.evaluation_set_scores}
        if set(reports) != set_names or set(resamples) != set_names:
            raise ValueError("Each evaluation set of the scores needs a report and resamples.")
        with begin_write(self.database_path) as connection:
            connection.execute("DELETE FROM submission_scores WHERE submission_id = ?",
                               (scoring.submission_id,))
            connection.execute(
                "INSERT OR REPLACE INTO submission_scorings (submission_id, status, message,"
                " notes, model_compatible_set, settings_fingerprint,"
                " evaluation_sets_fingerprint, scored_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (scoring.submission_id, scoring.status, scoring.message,
                 json.dumps(list(scoring.notes)), scoring.model_compatible_set,
                 scoring.settings_fingerprint, scoring.evaluation_sets_fingerprint,
                 scoring.scored_at.isoformat()))
            for scores in scoring.evaluation_set_scores:
                connection.execute(
                    f"INSERT INTO submission_scores ({_SCORES_COLUMNS}, report, resamples)"
                    f" VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (scoring.submission_id, scores.evaluation_set,
                     json.dumps(list(scores.context_offsets)),
                     json.dumps(list(scores.in_split_offsets)),
                     scores.evaluation_set_fingerprint, json.dumps(list(scores.attributes)),
                     metric_values_to_json(scores.metrics), json.dumps(scores.num_invalid),
                     json.dumps(list(scores.missing_attributes)),
                     json.dumps(list(scores.missing_segment_ids)),
                     json.dumps(reports[scores.evaluation_set]),
                     resamples_to_bytes(resamples[scores.evaluation_set])))

    def get_score_report(self, submission_id: int,
                         evaluation_set: str) -> dict[str, T.Any] | None:
        """Return the `evaluation_report.to_json_dict` document of a submission on an evaluation
        set, None if it is not scored on it."""
        with connect(self.database_path) as connection:
            row = connection.execute(
                "SELECT report FROM submission_scores WHERE submission_id = ? AND"
                " evaluation_set = ?", (submission_id, evaluation_set)).fetchone()
        return None if row is None else json.loads(row["report"])

    def get_resamples(self, submission_id: int, evaluation_set: str,
                      evaluation_set_fingerprint: str) -> ie.MetricValues[np.ndarray]:
        """Return the resampled values (`resample_result`) of a submission on an evaluation set.

        Raises:
            NotFoundError: If they are not stored for the set with this fingerprint, e.g. since the
                submission has been deleted or scored again since its scores were read.
        """
        with connect(self.database_path) as connection:
            row = connection.execute(
                "SELECT resamples FROM submission_scores WHERE submission_id = ? AND"
                " evaluation_set = ? AND evaluation_set_fingerprint = ?",
                (submission_id, evaluation_set, evaluation_set_fingerprint)).fetchone()
        if row is None:
            raise NotFoundError(f"File #{submission_id} has no resamples on the {evaluation_set}"
                                f" set that it was scored on.")
        return resamples_from_bytes(row["resamples"])


def remove_class_scores(report: T.Mapping[str, T.Any]) -> dict[str, T.Any]:
    """Return a copy of a score report (`ScoreStore.get_score_report`) with its per-class scores
    and confusion matrices (`classes`) set to None, e.g. for a private split
    (`datasets.DatasetContext.is_private_split`)."""
    return {**report, "classes": None}


def set_report_training_data(report: T.Mapping[str, T.Any],
                             submission: Submission) -> dict[str, T.Any]:
    """Return a copy of a score report (`ScoreStore.get_score_report`) of a submission with the
    training data and the split use that the archive has now. The stored report has those of the
    file header at scoring time, and an edit of the training data
    (`ModelArchive.set_method_training_data`) keeps the scores."""
    model = submission.model_info
    return {**report, "model": {**report["model"], **get_training_data_json(model)},
            "split_use": model.get_split_use(submission.split)}


def is_scoring_current(scoring: SubmissionScoring, submission: Submission,
                       context: DatasetContext, settings: ScoringSettings) -> bool:
    """Check whether a scoring holds for the current settings and evaluation sets, so that the
    submission need not be scored again. An 'error' scoring is not current."""
    if scoring.status == "error" or scoring.settings_fingerprint != settings.fingerprint:
        return False
    try:
        sets_fingerprint = get_evaluation_sets_fingerprint(
            context, submission.split, submission.context_offsets, submission.in_split_offsets)
    except ValueError:  # The split is no longer in the metadata.
        return False
    return scoring.evaluation_sets_fingerprint == sets_fingerprint


def get_unscored_reason(scoring: SubmissionScoring | None, is_current: bool,
                        is_pending: bool) -> str | None:
    """Explain why a submission has no current scores. Return None if it has them.

    Args:
        scoring: Its stored scoring, or None.
        is_current: Whether `scoring` is current (`is_scoring_current`).
        is_pending: Whether its scoring is queued or running.
    """
    if is_pending:
        return "Scoring…"
    if scoring is not None and scoring.status == "error":
        return f"{scoring.message} It is scored again when the server restarts."
    if scoring is None or not is_current:  # An 'error' scoring is not current.
        return "No scores for the current settings and metadata."
    if scoring.status == "failed":
        return scoring.message
    return None


def score_submission(
        archive: ModelArchive, context: DatasetContext, submission: Submission,
        settings: ScoringSettings
) -> tuple[SubmissionScoring, dict[str, dict[str, T.Any]], dict[str, ie.MetricValues[np.ndarray]]]:
    """Score a stored submission on its evaluation sets.

    A `ValueError` of the split, of reading the file or of selecting its evaluation sets, or a
    `PredictionFormatError` of the evaluation, e.g. of iRAP codes that differ from the metadata's,
    gives a 'failed' scoring with its message. Other errors are raised.

    Returns:
        The scoring, the reports and the resampled values for `ScoreStore.set_scoring`.
    """
    scored_at = get_utc_now()
    try:
        sets_fingerprint = get_evaluation_sets_fingerprint(
            context, submission.split, submission.context_offsets, submission.in_split_offsets)
    except ValueError as e:  # The split is not in the metadata, so the scoring is not current.
        return make_unscored_scoring(submission.id, "failed", str(e), settings), {}, {}

    def refuse(error: ValueError):
        return make_unscored_scoring(submission.id, "failed", str(error), settings,
                                     sets_fingerprint), {}, {}

    try:
        predictions = ie.read_predictions(archive.get_predictions_path(submission.id))
        selection = context.select_evaluation_sets(predictions, settings.missing_segment_policy)
    except ValueError as e:  # Also irap_evaluation.PredictionFormatError.
        return refuse(e)
    try:
        results = [score_predictions(predictions, s, settings) for s in selection.evaluation_sets]
    except ie.PredictionFormatError as e:
        return refuse(e)
    resamples = {r.evaluation_set.name: resample_result(r, settings) for r in results}
    scoring = SubmissionScoring(
        submission_id=submission.id, status="scored", message="", notes=selection.notes,
        model_compatible_set=selection.model_compatible_set_name,
        settings_fingerprint=settings.fingerprint, evaluation_sets_fingerprint=sets_fingerprint,
        scored_at=scored_at,
        evaluation_set_scores=tuple(EvaluationSetScores.from_result(r) for r in results))
    return scoring, {r.evaluation_set.name: to_json_dict(r) for r in results}, resamples
