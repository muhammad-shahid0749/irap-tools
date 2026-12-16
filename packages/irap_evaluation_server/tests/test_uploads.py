import dataclasses as dc
import hashlib
import json
import os
import time
import zipfile

import irap_evaluation as ie
import pyarrow.parquet as pq
import pytest
from irap_evaluation.prediction_io import HEADER_METADATA_KEY, to_arrow_table
from irap_evaluation_server import uploads
from irap_evaluation_server.components.formatting import _make_action_details_html
from irap_evaluation_server.header_fields import format_header_texts, parse_header_edits
from irap_evaluation_server.uploads import is_archive_upload, plan_upload, read_upload_headers
from run_helpers import (
    OTHER_SPLIT,
    add_model,
    make_model,
    with_context_offsets,
    with_model,
    with_split,
    write_upload,
)
from synthetic_vietnam import DATASET, SPLIT


def make_model_files(dataset_contexts, splits=(SPLIT, OTHER_SPLIT), **kwargs):
    """Make the predictions of the model on each split, by archive member name."""
    predictions = make_model(dataset_contexts, **kwargs)
    return {f"model/m.{split}.predictions.parquet": with_split(predictions, split)
            for split in splits}


def write_archive(path, member_name_to_contents, tmp_path, compression=zipfile.ZIP_STORED):
    """Write a .zip archive of predictions, or of texts for other files."""
    with zipfile.ZipFile(path, "w", compression=compression) as zip_file:
        zip_file.writestr("model/", "")  # A directory entry, which is skipped.
        for member_name, contents in member_name_to_contents.items():
            if isinstance(contents, str):
                zip_file.writestr(member_name, contents)
                continue
            member_path = tmp_path / "member.parquet"
            ie.write_predictions(member_path, contents)
            zip_file.write(member_path, member_name)
    return path


def plan_archive(archive, dataset_contexts, member_name_to_contents, tmp_path, seed=None):
    path = write_archive(archive.make_upload_path("m.zip"), member_name_to_contents, tmp_path)
    return plan_upload(archive, dataset_contexts, path, file_name="m.zip",
                       missing_segment_policy="invalid", seed=seed, description="all splits")


def read_member_sha256s(path):
    with zipfile.ZipFile(path) as zip_file:
        return {i.filename: hashlib.sha256(zip_file.read(i)).hexdigest()
                for i in zip_file.infolist() if not i.is_dir()}


def test_uploads_are_checked(archive, dataset_contexts):
    predictions = make_model(dataset_contexts)

    def plan(predictions, missing_segment_policy="invalid"):
        return plan_upload(archive, dataset_contexts, write_upload(archive, predictions),
                           file_name="m", missing_segment_policy=missing_segment_policy)

    other_dataset = dc.replace(predictions, header=dc.replace(predictions.header,
                                                              dataset="vietnam"))
    with pytest.raises(ValueError, match="dataset 'vietnam'"):
        plan(other_dataset)
    # Missing segments of the model-compatible set are a warning, or refused with 'error'.
    incomplete = ie.select_segments(predictions, predictions.segment_ids[:-3])
    assert any(note.startswith(f"{SPLIT}: No predictions for 3") and "scored as invalid" in note
               for note in plan(incomplete).notes)
    with pytest.raises(ValueError, match="No predictions for 3"):
        plan(incomplete, "error")
    wrong_codes = dc.replace(predictions, attribute_to_irap_codes={
        **predictions.attribute_to_irap_codes, "Curvature": (1, 3)})
    with pytest.raises(ie.PredictionFormatError, match="Curvature"):
        plan(wrong_codes)
    assert archive.list_models() == []


def test_remove_uploads(archive):
    archive.make_upload_path("m.parquet").write_bytes(b"x")
    assert archive.remove_uploads() == 1
    assert not list(archive.uploads_dir.iterdir())

    old_path = archive.make_upload_path("old.parquet")
    new_path = archive.make_upload_path("new.parquet")
    old_path.write_bytes(b"x")
    new_path.write_bytes(b"x")
    old_time_s = time.time() - 3600
    os.utime(old_path, (old_time_s, old_time_s))
    assert archive.remove_uploads(older_than_s=600) == 1
    assert list(archive.uploads_dir.iterdir()) == [new_path]


def test_upload_paths(archive):
    file_path = archive.make_upload_path("model.parquet")
    archive_path = archive.make_upload_path("MODEL.ZIP")
    assert not is_archive_upload(file_path)
    assert is_archive_upload(archive_path)
    for path in (file_path, archive_path):
        assert path.parent == archive.uploads_dir
        assert archive.get_upload_path(path.name) == path
    for name in ("../archive.sqlite3", f"../{file_path.name}", "x.zip", file_path.stem):
        assert archive.get_upload_path(name) is None


def test_discarded_upload_keeps_only_the_uploaded_file(archive, dataset_contexts):
    path = write_upload(archive, make_model(dataset_contexts, model_seed=1))
    planned = plan_upload(archive, dataset_contexts, path, file_name="m",
                          missing_segment_policy="invalid", seed=2)
    assert len(list(archive.uploads_dir.iterdir())) == 2  # With the rewritten file.
    planned.discard()
    assert list(archive.uploads_dir.iterdir()) == [path]


def test_upload_of_an_archive(archive, two_split_contexts, tmp_path):
    planned = plan_archive(archive, two_split_contexts,
                           make_model_files(two_split_contexts, model_seed=1), tmp_path)
    [uploaded_path] = planned.consumed_paths
    member_sha256s = read_member_sha256s(uploaded_path)
    submissions = planned.apply(archive, submitter="Alice")

    # The extracted files are stored, and the uploaded archive is removed.
    assert not list(archive.uploads_dir.iterdir())
    assert [(s.split, s.label, s.model.description) for s in submissions] == [
        (SPLIT, "m/seed1", "all splits"), (OTHER_SPLIT, "m/seed1", "all splits")]
    assert archive.list_submissions() == submissions[::-1]
    actions = archive.list_actions()[::-1]
    assert [a.submission_id for a in actions] == [s.id for s in submissions]
    for action, submission, (member_name, sha256) in zip(
            actions, submissions, member_sha256s.items(), strict=True):
        assert action.details == {"file_name": "m.zip", "archive_member": member_name,
                                  "notes": []}
        assert submission.file_sha256 == sha256
        assert hashlib.sha256(archive.get_predictions_path(submission.id).read_bytes()
                              ).hexdigest() == sha256


@pytest.mark.parametrize("compression", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
def test_read_upload_headers(archive, two_split_contexts, tmp_path, compression):
    files = make_model_files(two_split_contexts, model_seed=1)
    headers = [p.header for p in files.values()]
    path = write_archive(archive.make_upload_path("m.zip"), files, tmp_path, compression)
    assert read_upload_headers(path, file_name="m.zip") == headers
    path = write_upload(archive, next(iter(files.values())))
    assert read_upload_headers(path, file_name="m") == headers[:1]


def test_read_upload_headers_refuses_invalid_files(archive, two_split_contexts, tmp_path,
                                                   monkeypatch):
    files = make_model_files(two_split_contexts)
    path = write_archive(archive.make_upload_path("m.zip"),
                         {**files, "model/x.parquet": "not parquet"}, tmp_path)
    with pytest.raises(ValueError, match=r"^model/x\.parquet: "):
        read_upload_headers(path, file_name="m.zip")
    path = write_archive(archive.make_upload_path("m.zip"), files, tmp_path)
    monkeypatch.setattr(uploads, "MAX_UPLOAD_NUM_BYTES", 1000)
    with pytest.raises(ValueError, match="The files of the archive have more"):
        read_upload_headers(path, file_name="m.zip")


def test_archive_seed_replaces_the_seeds_of_all_files(archive, two_split_contexts, tmp_path):
    planned = plan_archive(archive, two_split_contexts,
                           make_model_files(two_split_contexts, model_seed=1), tmp_path, seed=5)
    submissions = planned.apply(archive, submitter="Alice")
    assert [s.label for s in submissions] == ["m/seed5", "m/seed5"]
    for submission in submissions:
        stored = ie.read_predictions(archive.get_predictions_path(submission.id))
        assert stored.header.model.seed == 5
    assert all(a.details["original_seed"] == 1 for a in archive.list_actions())
    assert not list(archive.uploads_dir.iterdir())


def test_files_with_unknown_training_data_adopt_the_methods(archive, two_split_contexts,
                                                            tmp_path):
    unknown = dict(training_splits=None, other_training_datasets=None)
    add_model(archive, two_split_contexts,
              with_model(make_model(two_split_contexts, model_seed=0), **unknown))
    archive.set_method_training_data(DATASET, "m", training_splits=(OTHER_SPLIT,),
                                     early_stopping_splits=(),
                                     other_training_datasets=("iRAP-BH",), actor="Bo")
    files = {name: with_model(predictions, **unknown) for name, predictions
             in make_model_files(two_split_contexts, model_seed=1).items()}
    planned = plan_archive(archive, two_split_contexts, files, tmp_path)
    assert [note for note in planned.notes if "unknown" in note] == [
        f"{split}: The file's {name} are unknown, so they are the method's: {value}."
        for split in (SPLIT, OTHER_SPLIT)
        for name, value in [("training splits", OTHER_SPLIT),
                            ("other training datasets", "iRAP-BH")]]
    # Not confirmed or recorded as changes, since the method requires them.
    assert planned.update.confirmations == []
    assert not any(key.startswith("original_")
                   for new in planned.update.new_submissions for key in new.details)
    for submission in planned.apply(archive, submitter="Al"):
        stored = ie.read_predictions(archive.get_predictions_path(submission.id))
        assert stored.header.model == submission.model_info
        assert (submission.training_splits, submission.other_training_datasets) == (
            (OTHER_SPLIT,), ("iRAP-BH",))
    # A file that states other training data is refused.
    stated = with_model(make_model(two_split_contexts, model_seed=2), training_splits=None,
                        other_training_datasets=("ImageNet-1k",))
    with pytest.raises(ValueError, match="differ in their other training datasets"):
        plan_upload(archive, two_split_contexts, write_upload(archive, stated),
                    file_name="m.parquet", missing_segment_policy="invalid")


def test_training_data_edited_to_unknown_is_the_methods_and_confirmed(archive,
                                                                       dataset_contexts):
    add_model(archive, dataset_contexts,
              make_model(dataset_contexts, model_seed=0, training_splits=()))
    path = write_upload(archive, make_model(dataset_contexts, model_seed=1,
                                            training_splits=(SPLIT,)))
    planned = plan_upload(archive, dataset_contexts, path, file_name="m",
                          missing_segment_policy="invalid",
                          header_edits={"training_splits": None})
    assert planned.update.confirmations == [
        f"Changes the training splits of the uploaded file from '{SPLIT}' to 'none'."]
    assert planned.update.new_submissions[0].details["original_training_splits"] == (SPLIT,)


def _make_files_of_two_models(dataset_contexts):
    files = make_model_files(dataset_contexts, splits=(SPLIT,), model_seed=1)
    other = make_model_files(dataset_contexts, splits=(OTHER_SPLIT,), model_seed=2)
    return files | other


def _make_files_of_two_offsets(dataset_contexts):
    files = make_model_files(dataset_contexts, splits=(SPLIT,))
    [(name, other)] = make_model_files(dataset_contexts, splits=(OTHER_SPLIT,)).items()
    return files | {name: with_context_offsets(other, (0,))}


def _make_one_split_twice(dataset_contexts):
    [predictions] = make_model_files(dataset_contexts, splits=(SPLIT,)).values()
    return {"a.parquet": predictions, "b.parquet": predictions}


@pytest.mark.parametrize("make_member_name_to_contents, message", [
    (_make_files_of_two_models,
     (rf"test\.predictions\.parquet: It is of the model m/seed2 on {DATASET}, but"
      rf" .*val\.predictions\.parquet is of m/seed1 on {DATASET}\.")),
    (_make_files_of_two_offsets,
     (r"test\.predictions\.parquet: It has the context offsets \(0,\), but"
      r" .*val\.predictions\.parquet has the context offsets \(0, -1\)\.")),
    (_make_one_split_twice, r"^b\.parquet: It is of the split 'val', like a\.parquet"),
    (lambda contexts: {**make_model_files(contexts), "model/notes.txt": "x"},
     r"only prediction files .* Other files: model/notes\.txt\.$"),
    (lambda contexts: {}, r"has no files"),
])
def test_archive_contents_are_checked(archive, two_split_contexts, tmp_path,
                                      make_member_name_to_contents, message):
    path = write_archive(archive.make_upload_path("m.zip"),
                         make_member_name_to_contents(two_split_contexts), tmp_path)
    with pytest.raises(ValueError, match=message):
        plan_upload(archive, two_split_contexts, path, file_name="m.zip",
                    missing_segment_policy="invalid")
    assert archive.list_models() == []
    assert list(archive.uploads_dir.iterdir()) == [path]


def test_upload_that_is_not_a_zip_archive_is_refused(archive, dataset_contexts):
    path = archive.make_upload_path("m.zip")
    path.write_bytes(b"not a zip")
    with pytest.raises(ValueError, match=r"m\.zip is not a \.zip archive"):
        plan_upload(archive, dataset_contexts, path, file_name="m.zip",
                    missing_segment_policy="invalid")
    assert path.exists()


def test_macos_metadata_in_an_archive_is_skipped(archive, two_split_contexts, tmp_path):
    files = make_model_files(two_split_contexts)
    planned = plan_archive(
        archive, two_split_contexts,
        {**files, **{f"__MACOSX/{name.replace('/', '/._')}": "x" for name in files}}, tmp_path)
    assert len(planned.update.new_submissions) == 2


def test_encrypted_archive_member_is_refused(archive, dataset_contexts):
    path = archive.make_upload_path("m.zip")
    with zipfile.ZipFile(path, "w") as zip_file:
        zip_file.writestr("m.parquet", b"x")
    data = bytearray(path.read_bytes())
    data[data.rfind(b"PK\x01\x02") + 8] |= 0x01  # The encryption flag of the central directory.
    path.write_bytes(data)
    with pytest.raises(ValueError, match=r"^m\.parquet: It cannot be extracted: .*encrypted"):
        plan_upload(archive, dataset_contexts, path, file_name="m.zip",
                    missing_segment_policy="invalid")
    assert list(archive.uploads_dir.iterdir()) == [path]


def test_header_edits_rewrite_the_file(archive, dataset_contexts):
    predictions = make_model(dataset_contexts, model_seed=1)
    uploaded_path = write_upload(archive, predictions)
    uploaded_sha256 = hashlib.sha256(uploaded_path.read_bytes()).hexdigest()
    edits = dict(
        context_offsets=(0,), in_split_offsets=(), method_name="edited",
        training_splits=(SPLIT,), early_stopping_splits=(), other_training_datasets=("iRAP-BH",),
        details={"commit": "abc"})
    planned = plan_upload(archive, dataset_contexts, uploaded_path, file_name="m",
                          missing_segment_policy="invalid", header_edits=edits)
    assert "Changes the method name of the uploaded file from 'm' to 'edited'." in (
        planned.update.confirmations)
    [submission] = planned.apply(archive, submitter="Al")
    stored = ie.read_predictions(archive.get_predictions_path(submission.id))
    assert stored.header.model == submission.model_info
    assert (stored.header.model.method_name, stored.header.context_offsets,
            stored.header.model.training_splits, stored.header.model.other_training_datasets,
            stored.header.model.details) == (
        "edited", (0,), (SPLIT,), ("iRAP-BH",), {"commit": "abc"})
    details = archive.list_actions()[0].details
    assert details["uploaded_file_sha256"] == uploaded_sha256
    assert details["original_method_name"] == "m"
    assert details["original_context_offsets"] == [0, -1]
    assert details["original_training_splits"] == []
    assert details["original_details"] is None


def test_header_edits_parse_only_changed_texts():
    initial = {"dataset": "iRAP-BH", "context_offsets": "0, -1", "in_split_offsets": "",
               "method_name": "m", "training_splits": "unknown", "early_stopping_splits": "",
               "other_training_datasets": "", "details": ""}
    edited = {**initial, "context_offsets": "0", "training_splits": "none",
              "other_training_datasets": "iRAP-BH, ImageNet-1k", "details": '{"commit": "abc"}'}
    assert parse_header_edits(initial, initial) == {}
    assert parse_header_edits(edited, initial) == {
        "context_offsets": (0,), "training_splits": (),
        "other_training_datasets": ("iRAP-BH", "ImageNet-1k"), "details": {"commit": "abc"}}
    assert parse_header_edits({}, {}) == {}

    def parse(**texts):
        return parse_header_edits({**initial, **texts}, initial)

    with pytest.raises(ValueError, match="offsets must be integers"):
        parse(context_offsets="0, x")
    with pytest.raises(ValueError, match="details must be a JSON object"):
        parse(details="[1, 2]")
    with pytest.raises(ValueError, match="Invalid JSON constant"):
        parse(details='{"x": NaN}')


@pytest.mark.parametrize("name, text, message", [
    ("dataset", " ", "dataset '', which is not configured"),
    ("method_name", "", "method name must not be blank"),
    ("in_split_offsets", "unknown", "in-split offsets cannot be unknown"),
    ("early_stopping_splits", "unknown", "early stopping splits cannot be unknown"),
])
def test_header_edits_without_a_required_value_are_refused(archive, dataset_contexts, name,
                                                           text, message):
    path = write_upload(archive, make_model(dataset_contexts, model_seed=1))
    with pytest.raises(ValueError, match=message):
        plan_upload(archive, dataset_contexts, path, file_name="m",
                    missing_segment_policy="invalid",
                    header_edits=parse_header_edits({name: text}, {name: "x"}))


def test_upload_refuses_edits_of_other_header_fields(archive, dataset_contexts):
    path = write_upload(archive, make_model(dataset_contexts, model_seed=1))
    with pytest.raises(TypeError, match=r"cannot change the header fields \['split'\]"):
        plan_upload(archive, dataset_contexts, path, file_name="m",
                    missing_segment_policy="invalid", header_edits={"split": "x"})


def test_header_edit_keeps_header_fields_unknown_to_this_version(archive, dataset_contexts):
    table = to_arrow_table(make_model(dataset_contexts, model_seed=1))
    header = json.loads(table.schema.metadata[HEADER_METADATA_KEY])
    header["future_field"] = 1
    path = archive.make_upload_path("m.parquet")
    pq.write_table(table.replace_schema_metadata(
        {HEADER_METADATA_KEY: json.dumps(header).encode()}), path)
    planned = plan_upload(archive, dataset_contexts, path, file_name="m",
                          missing_segment_policy="invalid", seed=2)
    [submission] = planned.apply(archive, submitter="Al")
    stored_metadata = pq.read_metadata(archive.get_predictions_path(submission.id)).metadata
    stored_header = json.loads(stored_metadata[HEADER_METADATA_KEY])
    assert (stored_header["future_field"], stored_header["model"]["seed"]) == (1, 2)


def test_header_edit_of_only_the_details_rewrites_the_file(archive, dataset_contexts):
    uploaded_path = write_upload(archive, make_model(dataset_contexts, model_seed=1))
    planned = plan_upload(archive, dataset_contexts, uploaded_path, file_name="m",
                          missing_segment_policy="invalid", header_edits={"details": {"a": 1}})
    [submission] = planned.apply(archive, submitter="Al")
    stored = ie.read_predictions(archive.get_predictions_path(submission.id))
    assert stored.header.model.details == {"a": 1}


def test_header_edits_parse_texts_without_initial_texts():
    assert parse_header_edits({"method_name": "x", "details": ""}, {}) == {"method_name": "x"}


def test_action_details_html_describes_original_header_values():
    html = _make_action_details_html({
        "original_training_splits": [], "original_early_stopping_splits": ["a", "b"],
        "original_context_offsets": [0, -1], "original_details": {"commit": "abc"},
        "original_seed": None, "split": "val"})
    for expected in ("Training splits in the file:</span> none",
                     "Early stopping splits in the file:</span> a, b",
                     "Context offsets in the file:</span> 0, -1",
                     '{&quot;commit&quot;: &quot;abc&quot;}', "Seed in the file:</span> none",
                     "Split:</span> val"):
        assert expected in html


def test_header_texts_of_an_archive_leave_differing_fields_blank(two_split_contexts):
    files = make_model_files(two_split_contexts, model_seed=1)
    headers = [p.header for p in files.values()]
    headers[1] = dc.replace(headers[1], context_offsets=(0,))
    texts, differing = format_header_texts(headers)
    assert differing == {"context_offsets"}
    assert (texts["context_offsets"], texts["method_name"]) == ("", "m")


def test_header_edits_refuse_invalid_headers(archive, dataset_contexts):
    predictions = make_model(dataset_contexts, model_seed=1)

    def plan(edits):
        return plan_upload(archive, dataset_contexts, write_upload(archive, predictions),
                           file_name="m", missing_segment_policy="invalid", header_edits=edits)

    with pytest.raises(ValueError, match="dataset 'other'"):
        plan({"dataset": "other"})
    with pytest.raises(ie.PredictionFormatError, match="in-split offsets"):
        plan({"context_offsets": (0,), "in_split_offsets": (-1,)})
    with pytest.raises(ie.PredictionFormatError, match="unknown splits"):
        plan({"training_splits": ("nope",)})
    with pytest.raises(ie.PredictionFormatError, match="contain the predicted dataset"):
        plan({"other_training_datasets": (DATASET,)})


def test_archive_header_edits_apply_to_all_members(archive, two_split_contexts, tmp_path):
    files = make_model_files(two_split_contexts, model_seed=1)
    path = write_archive(archive.make_upload_path("m.zip"), files, tmp_path)
    planned = plan_upload(archive, two_split_contexts, path, file_name="m.zip",
                          missing_segment_policy="invalid",
                          header_edits={"method_name": "edited", "details": {"commit": "abc"}})
    submissions = planned.apply(archive, submitter="Al")
    assert [s.label for s in submissions] == ["edited/seed1", "edited/seed1"]
    for submission in submissions:
        stored = ie.read_predictions(archive.get_predictions_path(submission.id))
        assert stored.header.model.method_name == "edited"
        assert stored.header.model.details == {"commit": "abc"}
    assert all(a.details["original_method_name"] == "m" for a in archive.list_actions())


def test_confirmation_lists_changes_of_files_other_than_the_first(archive, two_split_contexts,
                                                                   tmp_path):
    first, second = make_model_files(two_split_contexts, model_seed=1).items()
    files = {first[0]: with_model(first[1], details={"commit": "a"}),
             second[0]: with_model(second[1], details={"commit": "b"})}
    path = write_archive(archive.make_upload_path("m.zip"), files, tmp_path)
    planned = plan_upload(archive, two_split_contexts, path, file_name="m.zip",
                          missing_segment_policy="invalid",
                          header_edits={"details": {"commit": "a"}})
    assert [c for c in planned.update.confirmations if "uploaded file" in c] == [(
        "Changes the details of the uploaded files from '{\"commit\": \"b\"}' to"
        " '{\"commit\": \"a\"}'.")]


def test_archive_extraction_is_limited(archive, dataset_contexts, monkeypatch):
    monkeypatch.setattr(uploads, "MAX_UPLOAD_NUM_BYTES", 1000)
    path = archive.make_upload_path("m.zip")
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zip_file:
        zip_file.writestr("m.parquet", bytes(10 ** 6))  # A zip bomb, compressed to 1 kB.
    with pytest.raises(ValueError, match=r"^m\.parquet: The files of the archive have more"):
        plan_upload(archive, dataset_contexts, path, file_name="m.zip",
                    missing_segment_policy="invalid")
    assert list(archive.uploads_dir.iterdir()) == [path]  # Without the extracted part.
