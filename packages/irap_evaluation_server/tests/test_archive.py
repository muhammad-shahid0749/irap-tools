import hashlib
import io
import json
import os

import irap_evaluation as ie
import pytest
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

from irap_evaluation_server import archive as archive_module
from irap_evaluation_server.archive import (
    SCHEMA_VERSION,
    ModelArchive,
    NewSubmission,
    apply_planned_model_updates,
    describe_description_change,
    get_description_summary,
    make_label_file_name,
)
from irap_evaluation_server.database import NotFoundError, connect
from irap_evaluation_server.uploads import plan_upload


def plan_file(archive, dataset_contexts, uploaded_path, **kwargs):
    return plan_upload(archive, dataset_contexts, uploaded_path,
                       file_name="m.predictions.parquet", missing_segment_policy="invalid",
                       **kwargs)


def plan(archive, dataset_contexts, predictions, **kwargs):
    return plan_file(archive, dataset_contexts, write_upload(archive, predictions), **kwargs)


def test_upload_creates_a_model(archive, dataset_contexts):
    predictions = make_model(dataset_contexts, model_seed=1, training_splits=())
    uploaded_path = write_upload(archive, predictions)
    planned = plan_file(archive, dataset_contexts, uploaded_path, description=" first model ")
    assert planned.update.model is None and planned.update.confirmations == []
    uploaded_sha256 = hashlib.sha256(uploaded_path.read_bytes()).hexdigest()
    [submission] = planned.apply(archive, submitter="Al")

    assert not uploaded_path.exists()  # Moved into the archive.
    stored_path = archive.get_predictions_path(submission.id)
    assert hashlib.sha256(stored_path.read_bytes()).hexdigest() == uploaded_sha256
    model = submission.model
    assert (model.dataset, model.method_name, model.seed, model.label, model.description) == (
        DATASET, "m", 1, "m/seed1", "first model")
    assert (submission.split, submission.file_sha256) == (SPLIT, uploaded_sha256)
    assert submission.context_offsets == (0, -1)
    assert (submission.training_splits, submission.early_stopping_splits) == ((), ())
    assert submission.other_training_datasets == ()
    assert submission.model_info == ie.ModelInfo("m", (), (), 1, other_training_datasets=())
    assert submission.output_kind == "probs"
    assert submission.num_segments == predictions.num_segments
    assert submission.num_attributes == len(predictions.attributes)
    assert submission.submitter == "Al"
    assert archive.list_models() == [model]
    assert archive.list_submissions() == [submission]
    assert archive.get_submission(submission.id) == submission

    [action] = archive.list_actions()
    assert (action.actor, action.action, action.model_id, action.model_label,
            action.submission_id) == ("Al", "upload", model.id, "m/seed1", submission.id)
    assert action.details == {"file_name": "m.predictions.parquet", "notes": []}


def test_reupload_replaces_the_split(archive, dataset_contexts):
    first = add_model(archive, dataset_contexts, make_model(dataset_contexts, random_seed=1))
    planned = plan(archive, dataset_contexts, make_model(dataset_contexts, random_seed=2))
    assert planned.update.model == first.model
    assert planned.update.replaced == {SPLIT: first}
    [confirmation] = planned.update.confirmations
    assert (f"Replaces and permanently deletes the {SPLIT} prediction file #{first.id} of m"
            in confirmation)
    # The dry run of the plan keeps the file.
    assert archive.get_submission(first.id) == first
    assert archive.get_predictions_path(first.id).exists()
    [second] = planned.apply(archive, submitter="Bo")

    assert second.model == first.model
    with pytest.raises(NotFoundError):
        archive.get_submission(first.id)
    assert not archive.get_predictions_path(first.id).parent.exists()
    assert archive.list_submissions() == [second]
    assert archive.list_model_submissions(first.model.id) == [second]
    upload, deletion = archive.list_actions()[:2]
    assert (upload.action, upload.submission_id, upload.details["replaced_submission_id"]) == (
        "upload", second.id, first.id)
    assert (deletion.action, deletion.submission_id, deletion.details) == (
        "delete", first.id, {"split": SPLIT, "by": "upload"})


def test_description_change_needs_confirmation(archive, dataset_contexts):
    predictions = make_model(dataset_contexts)
    first = add_model(archive, dataset_contexts, predictions, description="first")
    assert first.model.description == "first"
    planned = plan(archive, dataset_contexts, predictions, description="second")
    assert any("Changes the description of m/seed0 from 'first' to 'second'" in c
               for c in planned.update.confirmations)
    second = planned.apply(archive, submitter="Al")[0]
    assert second.model.description == "second"
    assert [a.action for a in archive.list_actions()[:3]] == [
        "upload", "delete", "edit_description"]
    # A blank description keeps it.
    third = add_model(archive, dataset_contexts, predictions, description=None)
    assert third.model.description == "second"

    edited = archive.set_model_description(first.model.id, " third ", actor="Bo")
    assert edited.description == "third"
    with pytest.raises(ValueError, match="unchanged"):
        archive.set_model_description(first.model.id, "third", actor="Bo")


def test_multiline_descriptions_are_shown_by_their_first_line():
    assert get_description_summary("Summary  \n\nDetails\nMore") == "Summary"
    assert get_description_summary("Summary") == "Summary"
    assert describe_description_change("m/seed0", "Old\n\nDetails", "New") == (
        "Changes the description of m/seed0 from 'Old …' to 'New'.")


def test_set_method_description(archive, dataset_contexts):
    first = add_model(archive, dataset_contexts, make_model(dataset_contexts, model_seed=1),
                      description="same")
    second = add_model(archive, dataset_contexts, make_model(dataset_contexts, model_seed=2))
    edited = archive.set_method_description(DATASET, "m", " same ", actor="Bo")
    assert [m.description for m in edited] == ["same", "same"]
    # Logged only on the changed model.
    assert [(a.model_id, a.details) for a in archive.list_actions()
            if a.action == "edit_description" and a.actor == "Bo"] == [
        (second.model.id, {"old_description": "", "description": "same"})]
    with pytest.raises(ValueError, match="unchanged"):
        archive.set_method_description(DATASET, "m", "same", actor="Bo")
    cleared = archive.set_method_description(DATASET, "m", " ", actor="Bo")
    assert [m.description for m in cleared] == ["", ""]
    assert archive.get_model(first.model.id).description == ""
    with pytest.raises(NotFoundError, match="no models"):
        archive.set_method_description(DATASET, "other", "O", actor="Bo")


def test_files_set_the_method_display_name(archive, dataset_contexts):
    first = add_model(archive, dataset_contexts, with_model(
        make_model(dataset_contexts, model_seed=1), method_display_name=" Model M "))
    assert (first.model.method_display_name, first.label, first.shown_label) == (
        "Model M", "m/seed1", "Model M/seed1")
    [action] = [a for a in archive.list_actions() if a.action == "edit_method_display_name"]
    assert action.details == {"old_display_name": None, "display_name": "Model M", "by": "upload"}
    # A file without one keeps it, and the models of the method share it.
    second = add_model(archive, dataset_contexts, make_model(dataset_contexts, model_seed=2))
    assert second.model.method_display_name == "Model M"
    other = add_model(archive, dataset_contexts, make_model(dataset_contexts, name="other"))
    assert other.model.method_display_name is None

    planned = plan(archive, dataset_contexts, with_model(
        make_model(dataset_contexts, model_seed=3), method_display_name="M"))
    assert any(f"Changes the display name of the method 'm' on {DATASET} from 'Model M' to 'M'" in c
               for c in planned.update.confirmations)
    planned.apply(archive, submitter="Al")
    assert {m.label: m.method_display_name for m in archive.list_models()} == {
        "m/seed1": "M", "m/seed2": "M", "m/seed3": "M", "other/seed0": None}


def test_an_entered_method_display_name_replaces_the_files(archive, dataset_contexts):
    predictions = with_model(make_model(dataset_contexts), method_display_name="From file")
    [first] = plan(archive, dataset_contexts, predictions,
                   method_display_name=" Entered ").apply(archive, submitter="Al")
    assert first.model.method_display_name == "Entered"
    stored = ie.read_predictions(archive.get_predictions_path(first.id))
    assert stored.header.model.method_display_name == "From file"
    with pytest.raises(ValueError, match="must not be blank"):
        plan(archive, dataset_contexts, predictions, method_display_name=" ")


def test_inherited_method_display_name(archive, dataset_contexts):
    predictions = make_model(dataset_contexts)
    named = with_model(predictions, method_display_name="From file").header
    assert archive.get_inherited_method_display_name([predictions.header]) is None
    add_model(archive, dataset_contexts, predictions)
    archive.set_method_display_name(DATASET, "m", "Stored", actor="Bo")
    assert archive.get_inherited_method_display_name([predictions.header]) == "Stored"
    assert archive.get_inherited_method_display_name([predictions.header, named]) == "From file"
    with pytest.raises(ValueError, match="different method display names"):
        archive.get_inherited_method_display_name(
            [named, with_model(predictions, method_display_name="Other").header])


def test_set_method_display_name(archive, dataset_contexts):
    first = add_model(archive, dataset_contexts, make_model(dataset_contexts, model_seed=1))
    second = add_model(archive, dataset_contexts, make_model(dataset_contexts, model_seed=2))
    edited = archive.set_method_display_name(DATASET, "m", " Model M ", actor="Bo")
    assert [m.shown_label for m in edited] == ["Model M/seed1", "Model M/seed2"]
    assert archive.get_submission(second.id).shown_label == "Model M/seed2"
    with pytest.raises(ValueError, match="unchanged"):
        archive.set_method_display_name(DATASET, "m", "Model M", actor="Bo")
    cleared = archive.set_method_display_name(DATASET, "m", " ", actor="Bo")
    assert [m.method_display_name for m in cleared] == [None, None]
    # Logged on the first model of the method.
    assert [(a.model_id, a.details) for a in archive.list_actions()
            if a.action == "edit_method_display_name"] == [
        (first.model.id, {"old_display_name": "Model M", "display_name": None}),
        (first.model.id, {"old_display_name": None, "display_name": "Model M"})]
    with pytest.raises(NotFoundError, match="no models"):
        archive.set_method_display_name(DATASET, "other", "O", actor="Bo")
    assert archive.get_method_models(DATASET, "m") == [m.model for m in (first, second)]
    assert [a.action for a in archive.list_actions(model_ids=[second.model.id])] == ["upload"]


def test_a_display_name_change_after_the_planning_is_refused(archive, dataset_contexts):
    add_model(archive, dataset_contexts, make_model(dataset_contexts, model_seed=1))
    # A new model of the method.
    planned = plan(archive, dataset_contexts, make_model(dataset_contexts, model_seed=2))
    archive.set_method_display_name(DATASET, "m", "M", actor="Bo")
    with pytest.raises(ValueError, match="display name of the method 'm' has changed"):
        planned.apply(archive, submitter="Al")


def test_seed_override_adds_another_model(archive, dataset_contexts):
    first = add_model(archive, dataset_contexts, make_model(dataset_contexts, model_seed=1))
    uploaded_path = write_upload(archive, make_model(dataset_contexts, model_seed=1))
    planned = plan_file(archive, dataset_contexts, uploaded_path, seed=2)
    uploaded_sha256 = hashlib.sha256(uploaded_path.read_bytes()).hexdigest()
    assert planned.update.model is None
    [second] = planned.apply(archive, submitter="Al")

    assert second.model.label == "m/seed2" and second.model != first.model
    stored = ie.read_predictions(archive.get_predictions_path(second.id))
    assert stored.header.model.seed == 2
    assert second.file_sha256 != uploaded_sha256
    details = archive.list_actions()[0].details
    assert (details["original_seed"], details["uploaded_file_sha256"]) == (1, uploaded_sha256)
    # The rewritten file is stored, and the uploaded one is removed.
    assert not list(archive.uploads_dir.iterdir())


def test_a_model_needs_a_seed(archive, dataset_contexts):
    path = write_upload(archive, make_model(dataset_contexts, model_seed=None))
    with pytest.raises(ValueError, match="The model has no seed. Enter one"):
        plan_upload(archive, dataset_contexts, path, file_name="m",
                    missing_segment_policy="invalid")
    assert list(archive.uploads_dir.iterdir()) == [path]  # Kept for a retry.
    planned = plan_upload(archive, dataset_contexts, path, file_name="m",
                          missing_segment_policy="invalid", seed=0)
    [submission] = planned.apply(archive, submitter="Al")
    assert submission.model.seed == 0


def test_models_of_a_method_need_the_same_training_splits(archive, dataset_contexts):
    add_model(archive, dataset_contexts,
              make_model(dataset_contexts, model_seed=0, training_splits=()))
    with pytest.raises(ValueError, match="differ in their training splits"):
        plan(archive, dataset_contexts,
             make_model(dataset_contexts, model_seed=1, training_splits=(SPLIT,)))
    # Unknown training splits are the method's (`uploads._get_adopted_training_data`).
    unknown = plan(archive, dataset_contexts,
                   make_model(dataset_contexts, model_seed=1, training_splits=None))
    assert unknown.update.new_submissions[0].model_info.training_splits == ()
    unknown.discard()
    with pytest.raises(ValueError, match="differ in their other training datasets"):
        plan(archive, dataset_contexts, with_model(
            make_model(dataset_contexts, model_seed=1), other_training_datasets=("iRAP-BH",)))
    add_model(archive, dataset_contexts,
              make_model(dataset_contexts, model_seed=1, training_splits=()))


def _add_method_models(archive, two_split_contexts, name="m"):
    """Add two models of a method with unknown other training datasets, one on two splits."""
    unknown = dict(other_training_datasets=None)
    first = make_model(two_split_contexts, name, model_seed=0)
    return [add_model(archive, two_split_contexts, with_model(first, **unknown)),
            add_model(archive, two_split_contexts,
                      with_model(with_split(first, OTHER_SPLIT), **unknown)),
            add_model(archive, two_split_contexts,
                      with_model(make_model(two_split_contexts, name, model_seed=1), **unknown))]


def test_the_training_data_of_a_method_is_edited_in_its_files(archive, two_split_contexts):
    submissions = _add_method_models(archive, two_split_contexts)
    other = add_model(archive, two_split_contexts, make_model(two_split_contexts, "n"))
    edited = archive.set_method_training_data(
        DATASET, "m", training_splits=(OTHER_SPLIT,), early_stopping_splits=(),
        other_training_datasets=("LVD-1689M", "iRAP-BH"), actor="Bo")
    assert sorted(s.id for s in edited) == sorted(s.id for s in submissions)
    for submission in edited:
        assert (submission.training_splits, submission.other_training_datasets) == (
            (OTHER_SPLIT,), ("LVD-1689M", "iRAP-BH"))
        path = archive.get_predictions_path(submission.id)
        assert ie.read_predictions(path).header.model == submission.model_info
        assert submission.file_sha256 == archive_module.compute_file_sha256(path)
    assert {s.file_sha256 for s in edited}.isdisjoint({s.file_sha256 for s in submissions})
    assert archive.get_submission(other.id) == other
    assert not list(archive.data_dir.glob("submissions.training_data.*"))
    actions = [a for a in archive.list_actions() if a.action == "edit_training_data"]
    assert sorted(a.model_id for a in actions) == sorted({s.model.id for s in submissions})
    assert actions[0].details == {
        "old_training_splits": [], "old_early_stopping_splits": [],
        "old_other_training_datasets": None, "training_splits": [OTHER_SPLIT],
        "early_stopping_splits": [], "other_training_datasets": ["LVD-1689M", "iRAP-BH"]}


def test_an_invalid_training_data_edit_changes_nothing(archive, two_split_contexts):
    submissions = _add_method_models(archive, two_split_contexts)
    edit = dict(training_splits=(), early_stopping_splits=(), other_training_datasets=None)
    with pytest.raises(ValueError, match="unchanged"):
        archive.set_method_training_data(DATASET, "m", **edit, actor="Bo")
    with pytest.raises(ie.PredictionFormatError, match="predicted dataset"):
        archive.set_method_training_data(DATASET, "m", **{**edit, "other_training_datasets":
                                                          (DATASET,)}, actor="Bo")
    with pytest.raises(NotFoundError):
        archive.set_method_training_data(DATASET, "x", **edit, actor="Bo")
    assert sorted(archive.list_submissions(), key=lambda s: s.id) == submissions


def test_the_files_are_restored_if_a_training_data_edit_fails(archive, two_split_contexts,
                                                              monkeypatch):
    submissions = _add_method_models(archive, two_split_contexts)
    hashes = [archive_module.compute_file_sha256(archive.get_predictions_path(s.id))
              for s in submissions]

    def fail(connection, dataset, method_name):
        raise ValueError("The check fails.")

    monkeypatch.setattr(archive_module, "_check_method_invariant", fail)
    with pytest.raises(ValueError, match="check fails"):
        archive.set_method_training_data(DATASET, "m", training_splits=None,
                                         early_stopping_splits=(),
                                         other_training_datasets=(), actor="Bo")
    assert [archive_module.compute_file_sha256(archive.get_predictions_path(s.id))
            for s in submissions] == hashes
    assert sorted(archive.list_submissions(), key=lambda s: s.id) == submissions


def test_unknown_split_names_are_refused(archive, dataset_contexts):
    path = write_upload(archive, make_model(dataset_contexts, training_splits=("trian",)))
    with pytest.raises(ie.PredictionFormatError, match=r"unknown splits \['trian'\]"):
        plan_upload(archive, dataset_contexts, path, file_name="m",
                    missing_segment_policy="invalid")
    assert path.exists()


def test_files_of_a_model_must_agree(archive, two_split_contexts):
    first = add_model(archive, two_split_contexts, make_model(two_split_contexts))
    hard = with_split(make_model(two_split_contexts, is_hard=True), OTHER_SPLIT)
    with pytest.raises(ValueError, match=r"would differ in output kind.*replace all its files"):
        plan(archive, two_split_contexts, hard)
    model = with_split(make_model(two_split_contexts), OTHER_SPLIT)
    other_offsets = with_context_offsets(model, (0,))
    with pytest.raises(ValueError, match="would differ in context offsets"):
        plan(archive, two_split_contexts, other_offsets)
    trained = with_split(make_model(two_split_contexts, training_splits=(SPLIT,)), OTHER_SPLIT)
    with pytest.raises(ValueError, match="would differ in training splits"):
        plan(archive, two_split_contexts, trained)
    pretrained = with_model(model, other_training_datasets=("ImageNet-1k",))
    with pytest.raises(ValueError, match="would differ in other training datasets"):
        plan(archive, two_split_contexts, pretrained)

    # Replacing the only file may change them.
    second = add_model(archive, two_split_contexts, make_model(two_split_contexts, is_hard=True))
    assert (second.model, second.output_kind) == (first.model, "hard")


def test_a_change_after_the_planning_is_refused(archive, dataset_contexts):
    uploaded_path = write_upload(archive, make_model(dataset_contexts, random_seed=1))
    planned = plan_file(archive, dataset_contexts, uploaded_path)
    other = plan(archive, dataset_contexts, make_model(dataset_contexts, random_seed=2))
    other.apply(archive, submitter="Bo")
    with pytest.raises(ValueError, match="model m/seed0 has changed since the files were checked"):
        planned.apply(archive, submitter="Al")
    assert uploaded_path.exists()  # Kept for a retry.

    replanned = plan_file(archive, dataset_contexts, uploaded_path)
    newer = plan(archive, dataset_contexts, make_model(dataset_contexts, random_seed=3))
    newer.apply(archive, submitter="Bo")
    with pytest.raises(ValueError, match="files of m/seed0 have changed"):
        replanned.apply(archive, submitter="Al")


def test_updates_applied_together_are_all_stored_or_none(archive, dataset_contexts):
    first = plan(archive, dataset_contexts, make_model(dataset_contexts, "a"))
    stale = plan(archive, dataset_contexts, make_model(dataset_contexts, "b", random_seed=1))
    add_model(archive, dataset_contexts, make_model(dataset_contexts, "b", random_seed=2))
    with pytest.raises(ValueError, match="model b/seed0 has changed"):
        apply_planned_model_updates(archive, [first, stale], submitter="Al")
    assert [m.label for m in archive.list_models()] == ["b/seed0"]

    replanned = plan(archive, dataset_contexts, make_model(dataset_contexts, "a"))
    with pytest.raises(ValueError, match="distinct models"):
        apply_planned_model_updates(archive, [replanned, replanned], submitter="Al")
    updated = plan(archive, dataset_contexts, make_model(dataset_contexts, "b", random_seed=3))
    stored = apply_planned_model_updates(
        archive, [plan(archive, dataset_contexts, make_model(dataset_contexts, "a")), updated],
        submitter="Al")
    assert [s.label for s in stored] == ["a/seed0", "b/seed0"]
    assert sorted(s.label for s in archive.list_submissions()) == ["a/seed0", "b/seed0"]


def test_delete_a_submission(archive, two_split_contexts):
    predictions = make_model(two_split_contexts)
    first = add_model(archive, two_split_contexts, predictions)
    other = add_model(archive, two_split_contexts, with_split(predictions, OTHER_SPLIT))

    assert archive.delete_submission(first.id, actor="Bo").id == first.id
    assert not archive.get_predictions_path(first.id).parent.exists()
    with pytest.raises(NotFoundError):
        archive.get_submission(first.id)
    with pytest.raises(NotFoundError):
        archive.delete_submission(first.id, actor="Bo")

    assert archive.list_submissions() == [other]
    with pytest.raises(ValueError, match="last file of m/seed0. Delete the model instead"):
        archive.delete_submission(other.id, actor="Bo")
    action = archive.list_actions()[0]
    assert (action.action, action.model_label, action.submission_id, action.details) == (
        "delete", "m/seed0", first.id, {"split": SPLIT})


def test_delete_a_model(archive, two_split_contexts):
    predictions = with_model(make_model(two_split_contexts, model_seed=1),
                             method_display_name="M")
    first = add_model(archive, two_split_contexts, predictions)
    second = add_model(archive, two_split_contexts, with_split(predictions, OTHER_SPLIT))
    other = add_model(archive, two_split_contexts, make_model(two_split_contexts, model_seed=2))
    model = second.model
    deleted = archive.delete_model(model.id, actor="Bo")
    assert [s.id for s in deleted] == [second.id, first.id]
    assert archive.list_models() == [other.model]
    assert [p.name for p in archive.submissions_dir.iterdir()] == [str(other.id)]
    assert [(a.action, a.model_label, a.submission_id, a.details)
            for a in archive.list_actions(model_ids=[model.id])[:3]] == [
        ("delete_model", "m/seed1", None, {}),
        ("delete", "m/seed1", first.id, {"split": SPLIT, "by": "delete_model"}),
        ("delete", "m/seed1", second.id, {"split": OTHER_SPLIT, "by": "delete_model"})]
    with pytest.raises(NotFoundError):
        archive.delete_model(model.id, actor="Bo")

    # The method keeps its display name until its last model is deleted.
    assert archive.get_model(other.model.id).method_display_name == "M"
    archive.delete_model(other.model.id, actor="Bo")
    # An upload creates the model again, with a new id.
    again = add_model(archive, two_split_contexts, make_model(two_split_contexts, model_seed=1))
    assert again.model.method_display_name is None
    assert again.model.id not in {model.id, other.model.id}


def test_delete_a_method(archive, two_split_contexts):
    predictions = with_model(make_model(two_split_contexts, model_seed=1),
                             method_display_name="M")
    first = add_model(archive, two_split_contexts, predictions)
    second = add_model(archive, two_split_contexts, with_split(predictions, OTHER_SPLIT))
    third = add_model(archive, two_split_contexts, make_model(two_split_contexts, model_seed=2))
    other = add_model(archive, two_split_contexts, make_model(two_split_contexts, name="o"))
    deleted = archive.delete_method(DATASET, "m", actor="Bo")
    assert [s.id for s in deleted] == [second.id, first.id, third.id]
    assert archive.list_models() == [other.model]
    assert [p.name for p in archive.submissions_dir.iterdir()] == [str(other.id)]
    assert [(a.action, a.model_label, a.submission_id, a.details) for a in archive.list_actions(
        model_ids=[first.model.id, third.model.id])[:5]] == [
        ("delete_model", "m/seed2", None, {"by": "delete_method"}),
        ("delete", "m/seed2", third.id, {"split": SPLIT, "by": "delete_model"}),
        ("delete_model", "m/seed1", None, {"by": "delete_method"}),
        ("delete", "m/seed1", first.id, {"split": SPLIT, "by": "delete_model"}),
        ("delete", "m/seed1", second.id, {"split": OTHER_SPLIT, "by": "delete_model"})]
    with pytest.raises(NotFoundError):
        archive.delete_method(DATASET, "m", actor="Bo")
    # The display name is deleted with the method.
    again = add_model(archive, two_split_contexts, make_model(two_split_contexts, model_seed=1))
    assert again.model.method_display_name is None


def test_download_and_upload_the_files_of_a_model(archive, two_split_contexts):
    predictions = make_model(two_split_contexts)
    submissions = [add_model(archive, two_split_contexts, predictions),
                   add_model(archive, two_split_contexts, with_split(predictions, OTHER_SPLIT))]
    model = submissions[0].model
    path = archive.make_upload_path("m.zip")
    with path.open("wb") as file:
        archive.write_model_predictions_zip(model.id, file)
    archive.delete_model(model.id, actor="Bo")
    with pytest.raises(NotFoundError):
        archive.write_model_predictions_zip(model.id, io.BytesIO())

    planned = plan_upload(archive, two_split_contexts, path, file_name="m.zip",
                          missing_segment_policy="invalid")
    uploaded = planned.apply(archive, submitter="Al")
    assert ({(s.split, s.file_sha256) for s in uploaded}
            == {(s.split, s.file_sha256) for s in submissions})


def test_actions_need_an_actor(archive, dataset_contexts):
    planned = plan(archive, dataset_contexts, make_model(dataset_contexts))
    with pytest.raises(ValueError, match="actor of an action"):
        planned.apply(archive, submitter=" ")
    submission = add_model(archive, dataset_contexts, make_model(dataset_contexts))
    for change in (lambda: archive.delete_submission(submission.id, actor=""),
                   lambda: archive.delete_model(submission.model.id, actor=""),
                   lambda: archive.delete_method(DATASET, "m", actor=""),
                   lambda: archive.set_model_description(submission.model.id, "x", actor=""),
                   lambda: archive.set_method_description(DATASET, "m", "x", actor=""),
                   lambda: archive.set_method_display_name(DATASET, "m", "x", actor="")):
        with pytest.raises(ValueError, match="actor of an action"):
            change()
    with pytest.raises(NotFoundError):
        archive.get_submission(submission.id + 1)
    with pytest.raises(NotFoundError):
        archive.get_model(submission.model.id + 1)


def test_failed_storing_moves_back_all_files(archive, two_split_contexts, monkeypatch):
    new_submissions = []
    for split in (SPLIT, OTHER_SPLIT):
        predictions = with_split(make_model(two_split_contexts), split)
        path = write_upload(archive, predictions)
        new_submissions.append(NewSubmission.from_predictions(predictions, path, details={},
                                                              notes=()))
    update = archive.plan_model_update(new_submissions, action="upload", description=None)

    def fail(*args):
        raise RuntimeError("after the moves")

    # Called after the files are moved, in the transaction.
    monkeypatch.setattr(archive_module, "_get_submission", fail)
    with pytest.raises(RuntimeError, match="after the moves"):
        archive.apply_model_update(update, submitter="Al")
    assert all(new.file_path.exists() for new in new_submissions)
    assert not archive.get_predictions_path(1).exists()
    assert not archive.get_predictions_path(2).exists()
    assert archive.list_models() == []
    assert archive.list_actions() == []


def test_a_deletion_while_a_failed_update_moves_back_keeps_its_file(archive, dataset_contexts,
                                                                    monkeypatch):
    other = add_model(archive, dataset_contexts, make_model(dataset_contexts, model_seed=1))
    planned = plan(archive, dataset_contexts, make_model(dataset_contexts, model_seed=2))
    [new] = planned.update.new_submissions
    replace = os.replace

    def fail(*args):
        raise RuntimeError("after the moves")

    def delete_other_then_replace(source, target):
        # The lock is released before the file is moved back, so another deletion can run.
        if target == new.file_path:
            archive.delete_model(other.model.id, actor="Bo")
        replace(source, target)

    monkeypatch.setattr(archive_module, "_get_submission", fail)
    monkeypatch.setattr(archive_module.os, "replace", delete_other_then_replace)
    with pytest.raises(RuntimeError, match="after the moves"):
        planned.apply(archive, submitter="Al")
    assert new.file_path.exists()
    assert archive.list_models() == []
    assert not archive.get_predictions_path(other.id).parent.exists()


def test_a_failed_replacement_keeps_the_old_file(archive, dataset_contexts, monkeypatch):
    first = add_model(archive, dataset_contexts, make_model(dataset_contexts, random_seed=1))
    planned = plan(archive, dataset_contexts, make_model(dataset_contexts, random_seed=2))

    def fail(*args):
        raise RuntimeError("after the moves")

    with monkeypatch.context() as patch:
        patch.setattr(archive_module, "_get_submission", fail)
        with pytest.raises(RuntimeError, match="after the moves"):
            planned.apply(archive, submitter="Al")
    assert archive.list_submissions() == [first]
    assert archive.get_predictions_path(first.id).exists()


def test_a_replaced_file_that_cannot_be_removed_is_removed_later(archive, dataset_contexts,
                                                                 monkeypatch, caplog):
    first = add_model(archive, dataset_contexts, make_model(dataset_contexts, random_seed=1))
    planned = plan(archive, dataset_contexts, make_model(dataset_contexts, random_seed=2))

    def fail(path):
        raise PermissionError(f"{path} is open")

    with monkeypatch.context() as patch:
        patch.setattr(archive_module.shutil, "rmtree", fail)
        [second] = planned.apply(archive, submitter="Al")
    assert archive.list_submissions() == [second]
    assert archive.get_predictions_path(first.id).exists()
    assert f"deleted submission #{first.id} failed" in caplog.text
    archive.delete_model(second.model.id, actor="Al")
    assert not list(archive.submissions_dir.iterdir())


def test_a_long_label_is_cut_in_a_file_name():
    file_name = make_label_file_name("m" * 300, ".s.predictions.zip")
    assert len(file_name.encode()) <= ie.MAX_FILE_NAME_BYTES
    assert file_name.endswith(".s.predictions.zip")


def test_updates_are_of_one_model(archive, two_split_contexts):
    def make_new(predictions):
        return NewSubmission.from_predictions(predictions, write_upload(archive, predictions),
                                              details={}, notes=())

    predictions = make_model(two_split_contexts)
    with pytest.raises(ValueError, match="several models"):
        archive.plan_model_update(
            [make_new(predictions), make_new(with_model(with_split(predictions, OTHER_SPLIT),
                                                        seed=3))],
            action="upload", description=None)
    with pytest.raises(ValueError, match="a split twice"):
        archive.plan_model_update([make_new(predictions)] * 2, action="upload",
                                  description=None)
    with pytest.raises(ValueError, match="different method display names"):
        archive.plan_model_update(
            [make_new(with_model(predictions, method_display_name="A")),
             make_new(with_model(with_split(predictions, OTHER_SPLIT), method_display_name="B"))],
            action="upload", description=None)


@pytest.mark.parametrize("model_seed, seed", [(2**63, None), (None, 2**63)])
def test_seed_must_fit_64_bits(archive, dataset_contexts, model_seed, seed):
    path = write_upload(archive, make_model(dataset_contexts, model_seed=model_seed))
    with pytest.raises(ValueError, match="64-bit"):
        plan_upload(archive, dataset_contexts, path, file_name="m",
                    missing_segment_policy="invalid", seed=seed)
    assert path.exists()


#: The objects of the score cache in the archive database of version 1 (commit c084f1a, the first
#: in production), without the columns that do not matter for the migration.
_SCORE_CACHE_OF_VERSION_1 = """
CREATE TABLE submission_scorings (
    submission_id INTEGER PRIMARY KEY REFERENCES submissions (id) ON DELETE CASCADE
);
CREATE TABLE result_cache (key TEXT PRIMARY KEY);
CREATE TABLE result_submissions (
    key TEXT NOT NULL REFERENCES result_cache (key) ON DELETE CASCADE,
    submission_id INTEGER NOT NULL REFERENCES submissions (id)
);
CREATE TRIGGER delete_submission_results AFTER DELETE ON submissions BEGIN
    DELETE FROM result_cache
    WHERE key IN (SELECT key FROM result_submissions WHERE submission_id = OLD.id);
END;
"""


def _remove_other_training_datasets(connection):
    """Remove the column of the other training datasets, which version 6 added
    (`archive._add_other_training_datasets`), so that the submissions table is that of
    version 5."""
    connection.execute("ALTER TABLE submissions DROP COLUMN other_training_datasets")


def _remove_in_split_offsets(connection):
    """Remove the columns of the in-split offsets, which version 4 added
    (`archive._add_in_split_offsets`), and of the other training datasets, so that the
    submissions table is that of version 3."""
    _remove_other_training_datasets(connection)
    connection.execute("ALTER TABLE submissions DROP COLUMN in_split_offsets")


def test_the_score_cache_is_dropped_from_an_archive_of_version_1(archive, dataset_contexts):
    submission = add_model(archive, dataset_contexts, make_model(dataset_contexts, "m"))
    with connect(archive.database_path) as connection:
        _remove_in_split_offsets(connection)
        connection.executescript(_SCORE_CACHE_OF_VERSION_1)
        connection.execute("INSERT INTO submission_scorings VALUES (?)", (submission.id,))
        connection.execute("INSERT INTO result_cache VALUES ('k')")
        connection.execute("INSERT INTO result_submissions VALUES ('k', ?)", (submission.id,))
        connection.execute("PRAGMA user_version = 1")
    ModelArchive(archive.data_dir)
    with connect(archive.database_path) as connection:
        names = {r["name"] for r in connection.execute("SELECT name FROM sqlite_master")}
        assert connection.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
    assert not names & {"submission_scorings", "result_cache", "result_submissions",
                        "delete_submission_results"}


def test_intersect_segments_is_replaced_in_an_archive_of_version_2(archive):
    old_details = [{"members": [], "intersect_segments": True, "notes": []},
                   {"members": [], "intersect_segments": False}]
    with connect(archive.database_path) as connection:
        _remove_in_split_offsets(connection)
        for i, details in enumerate(old_details):
            connection.execute("INSERT INTO actions VALUES (?, '', '', 'ensemble', 1, 'e', 1, ?)",
                               (i, json.dumps(details)))
        connection.execute("PRAGMA user_version = 2")
    ModelArchive(archive.data_dir)
    with connect(archive.database_path) as connection:
        new_details = [json.loads(r["details"])
                       for r in connection.execute("SELECT details FROM actions ORDER BY id")]
    assert new_details == [
        {"members": [], "segment_combination": "intersection", "attribute_combination": "same",
         "notes": []},
        {"members": [], "segment_combination": "same", "attribute_combination": "same"}]


def test_in_split_offsets_are_read_from_the_files_in_an_archive_of_version_3(archive,
                                                                             dataset_contexts):
    submissions = [add_model(archive, dataset_contexts, with_context_offsets(
        make_model(dataset_contexts, name), (0, -1), in_split_offsets))
        for name, in_split_offsets in (("m", ()), ("s", (-1,)))]
    with connect(archive.database_path) as connection:
        _remove_in_split_offsets(connection)
        connection.execute("PRAGMA user_version = 3")
    ModelArchive(archive.data_dir)
    assert sorted(archive.list_submissions(), key=lambda s: s.id) == submissions
    assert [s.in_split_offsets for s in submissions] == [(), (-1,)]
    with connect(archive.database_path) as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION


def test_other_training_datasets_are_read_from_the_files_in_an_archive_of_version_5(
        archive, dataset_contexts):
    submissions = [add_model(archive, dataset_contexts, with_model(
        make_model(dataset_contexts, name), other_training_datasets=datasets))
        for name, datasets in (("m", None), ("n", ()), ("o", ("iRAP-BH",)))]
    with connect(archive.database_path) as connection:
        _remove_other_training_datasets(connection)
        connection.execute("PRAGMA user_version = 5")
    ModelArchive(archive.data_dir)
    assert sorted(archive.list_submissions(), key=lambda s: s.id) == submissions
    assert [s.other_training_datasets for s in submissions] == [None, (), ("iRAP-BH",)]
    with connect(archive.database_path) as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION


def test_a_migration_from_version_3_needs_the_files(archive, dataset_contexts):
    submission = add_model(archive, dataset_contexts, make_model(dataset_contexts, "m"))
    archive.get_predictions_path(submission.id).unlink()
    with connect(archive.database_path) as connection:
        _remove_in_split_offsets(connection)
        connection.execute("PRAGMA user_version = 3")
    with pytest.raises(FileNotFoundError):
        ModelArchive(archive.data_dir)
    # The failed migration is rolled back.
    with connect(archive.database_path) as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 3


def _make_archive_of_version_4(archive, dataset_contexts):
    """Add two models, the method 'm' with a display name, and give them the dataset 'vietnam' in
    the rows and files, as in an archive of version 4."""
    submissions = [add_model(archive, dataset_contexts, make_model(dataset_contexts, name))
                   for name in ("m", "n")]
    archive.set_method_display_name(DATASET, "m", "M", actor="Bo")
    with connect(archive.database_path) as connection:
        for submission in submissions:
            path = archive.get_predictions_path(submission.id)
            old_path = path.with_name("old.parquet")
            ie.copy_predictions_with_fields(path, old_path, {"dataset": "vietnam"})
            os.replace(old_path, path)
            connection.execute("UPDATE submissions SET file_sha256 = ? WHERE id = ?",
                               (archive_module.compute_file_sha256(path), submission.id))
        connection.execute("UPDATE models SET dataset = 'vietnam'")
        connection.execute("UPDATE methods SET dataset = 'vietnam'")
        _remove_other_training_datasets(connection)
        connection.execute("PRAGMA user_version = 4")
    return submissions


def _read_file_states(archive, submissions):
    return [(ie.read_prediction_header(path).dataset, archive_module.compute_file_sha256(path))
            for path in (archive.get_predictions_path(s.id) for s in submissions)]


def test_datasets_are_renamed_in_an_archive_of_version_4(archive, dataset_contexts):
    submissions = _make_archive_of_version_4(archive, dataset_contexts)
    old_file_states = _read_file_states(archive, submissions)
    migrated = ModelArchive(archive.data_dir)
    new_name = "iRAP-Vietnam-2026-10-09"
    assert {(m.dataset, m.method_name, m.method_display_name) for m in migrated.list_models()} == {
        (new_name, "m", "M"), (new_name, "n", None)}
    renamed = sorted(migrated.list_submissions(), key=lambda s: s.id)
    assert [(s.id, s.split, s.num_segments) for s in renamed] == [
        (s.id, s.split, s.num_segments) for s in submissions]
    assert _read_file_states(archive, renamed) == [(new_name, s.file_sha256) for s in renamed]
    for submission in renamed:
        ie.read_predictions(archive.get_predictions_path(submission.id))  # Valid.
    # The original files are kept, with the hashes before and after.
    [backup_dir] = archive.data_dir.glob("submissions.v4.*.backup")
    manifest = json.loads((backup_dir / "renamed_datasets.json").read_text(encoding="utf-8"))
    assert [(e["submission_id"], e["old_dataset"], e["new_dataset"], e["new_file_sha256"])
            for e in manifest] == [(s.id, "vietnam", new_name, s.file_sha256) for s in renamed]
    assert [e["old_file_sha256"] for e in manifest] == [h for _, h in old_file_states]
    for submission, (_, old_hash) in zip(renamed, old_file_states, strict=True):
        backup_path = backup_dir / str(submission.id) / "predictions.parquet"
        assert archive_module.compute_file_sha256(backup_path) == old_hash
    assert not list(archive.data_dir.rglob("*.replacing"))
    with connect(archive.database_path) as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION


def test_a_file_of_another_dataset_stops_the_renaming(archive, dataset_contexts):
    submissions = _make_archive_of_version_4(archive, dataset_contexts)
    last_path = archive.get_predictions_path(submissions[-1].id)
    ie.copy_predictions_with_fields(last_path, last_path.with_name("other.parquet"),
                                    {"dataset": "other"})
    os.replace(last_path.with_name("other.parquet"), last_path)
    old_file_states = _read_file_states(archive, submissions)
    with pytest.raises(ie.PredictionFormatError, match="the dataset is 'other', not 'vietnam'"):
        ModelArchive(archive.data_dir)
    assert _read_file_states(archive, submissions) == old_file_states
    assert not list(archive.data_dir.glob("submissions.v4.*.backup"))
    assert not list(archive.data_dir.rglob("*.replacing"))
    with connect(archive.database_path) as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 4


def test_the_renamed_files_are_restored_if_the_migration_does_not_commit(archive,
                                                                         dataset_contexts,
                                                                         monkeypatch):
    submissions = _make_archive_of_version_4(archive, dataset_contexts)
    old_file_states = _read_file_states(archive, submissions)

    def fail(connection):
        raise RuntimeError("A later migration fails.")

    monkeypatch.setattr(archive_module, "SCHEMA_VERSION", SCHEMA_VERSION + 1)
    monkeypatch.setitem(archive_module._MIGRATIONS, SCHEMA_VERSION, fail)
    with pytest.raises(RuntimeError, match="later migration"):
        ModelArchive(archive.data_dir)
    assert _read_file_states(archive, submissions) == old_file_states
    assert not list(archive.data_dir.glob("submissions.v4.*.backup"))
    with connect(archive.database_path) as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 4
        assert {r[0] for r in connection.execute("SELECT dataset FROM models")} == {"vietnam"}
