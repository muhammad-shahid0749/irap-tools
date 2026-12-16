import asyncio
import dataclasses as dc
import functools

from run_helpers import make_model, write_upload

from irap_evaluation_server.components import changes
from irap_evaluation_server.uploads import plan_upload


@dc.dataclass
class _Client:
    is_deleted: bool = False


@dc.dataclass
class _StatusLabel:
    """The parts of a `ui.label` that `store_model_update` uses, without a running app."""

    client: _Client = dc.field(default_factory=_Client)
    text: str = ""
    kind: str = ""

    def set_text(self, text):
        self.text = text

    def classes(self, replace):
        self.kind = replace


def _store_upload(archive, dataset_contexts, worker, path, **kwargs):
    label = _StatusLabel()
    plan = functools.partial(plan_upload, archive, dataset_contexts, path, file_name="m",
                             missing_segment_policy="invalid", **kwargs)
    return asyncio.run(changes.store_model_update(
        plan, "Upload of", archive=archive, worker=worker, submitter="Al",
        status_label=label)), label


def test_a_stored_update_is_queued_for_scoring(archive, dataset_contexts, worker, monkeypatch):
    confirmed = []

    async def confirm_changes(title, items, action):
        confirmed.extend(items)
        return True

    monkeypatch.setattr(changes, "confirm_changes", confirm_changes)
    path = write_upload(archive, make_model(dataset_contexts, model_seed=1))
    # Rewritten with another seed, so that it has a temporary file.
    [submission], _ = _store_upload(archive, dataset_contexts, worker, path, seed=2)
    assert confirmed == ["Changes the seed of the uploaded file from '1' to '2'."]
    assert worker.is_scoring_pending(submission.id)
    assert not list(archive.uploads_dir.iterdir())


def test_a_refused_update_is_shown_and_logged(archive, dataset_contexts, worker, caplog):
    path = write_upload(archive, make_model(dataset_contexts, model_seed=None))
    result, label = _store_upload(archive, dataset_contexts, worker, path)
    assert result is None
    assert label.kind == "error" and "no seed" in label.text
    assert "Traceback" in caplog.text
    assert list(archive.uploads_dir.iterdir()) == [path]  # Kept for a retry.
