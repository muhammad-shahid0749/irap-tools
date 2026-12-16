"""The Models page (the list of models with the upload form, the form that creates an ensemble of
selected models, and the panel that adds the baselines of a dataset), and the endpoints for
uploading and downloading prediction files."""

import dataclasses as dc
import functools
import typing as T
from pathlib import Path

import irap_evaluation as ie
from fastapi import HTTPException, Request
from fastapi.responses import FileResponse, RedirectResponse
from irap_data.metadata import TRAINING_SPLIT
from nicegui import app, run, ui

from ..accounts import can_write
from ..archive import ModelArchive, get_download_file_name
from ..baseline_models import (
    CLASS_PSEUDO_COUNT,
    NUM_PRIOR_RANDOM_MODELS,
    prepare_baselines,
)
from ..components.account_sessions import AccountSessions
from ..components.changes import store_model_update, store_model_updates
from ..components.downloads import PARQUET_MEDIA_TYPE
from ..components.ensemble_form import EnsembleForm
from ..components.formatting import make_code_spans_html
from ..components.models_table import (
    MODEL_CHECKBOX_CHANGE_HANDLER,
    MODELS_TABLE_LEGEND,
    make_check_models_js,
    make_models_table_html,
)
from ..components.native_controls import (
    create_file_upload_input,
    create_native_button,
    create_native_input,
    create_native_select,
    create_native_textarea,
    set_native_button_enabled,
    set_native_input_placeholder,
    set_status,
)
from ..components.page_frame import (
    PREDICTION_FORMAT_URL,
    create_collapsible_panel,
    create_page_frame,
    create_write_permission_panel,
)
from ..components.routes import (
    MODELS_PAGE_PATH,
    PREDICTIONS_DOWNLOAD_PATH,
    SCORES_PAGE_PATH,
    UPLOAD_PATH,
    get_model_page_path,
    get_models_page_path,
)
from ..components.view_queries import select_matching_names
from ..database import NotFoundError
from ..datasets import DatasetContext
from ..header_fields import HEADER_FIELDS, format_header_texts, parse_header_edits
from ..model_listing import MethodGroup, ModelSummary, summarize_models_by_method
from ..scoring_worker import ScoringWorker
from ..uploads import (
    MAX_UPLOAD_NUM_BYTES,
    MAX_UPLOAD_SIZE_TEXT,
    parse_optional_text,
    parse_seed,
    plan_upload,
    read_upload_headers,
)

#: Uploaded files that are not stored are removed after this time, e.g. those of a closed page
#: whose client NiceGUI has not deleted.
_ABANDONED_UPLOAD_AGE_S = 24 * 3600
_UPLOAD_TOO_LARGE_MESSAGE = f"A file can have at most {MAX_UPLOAD_SIZE_TEXT}."
_UPLOAD_FORM_TITLE = "Upload predictions"

async def _write_upload(request: Request, path: Path) -> None:
    """Write the body of an upload request to `path`. Remove `path` if that fails, also if the
    client disconnects.

    Raises:
        HTTPException: 413 if the body has more than `uploads.MAX_UPLOAD_NUM_BYTES`.
    """
    num_bytes = 0
    try:
        with path.open("wb") as file:
            async for chunk in request.stream():
                num_bytes += len(chunk)
                if num_bytes > MAX_UPLOAD_NUM_BYTES:
                    raise HTTPException(status_code=413, detail=_UPLOAD_TOO_LARGE_MESSAGE)
                file.write(chunk)
    except BaseException:
        path.unlink(missing_ok=True)
        raise


@dc.dataclass
class _UploadFormState:
    """The state of the upload form of one page.

    Attributes:
        upload_id: The latest upload of the file input (see `create_file_upload_input`).
        upload_path: The file of that upload (see `ModelArchive.get_upload_path`), from
            when it is uploaded until a check takes it.
        is_uploading: Whether the latest upload is in progress.
        is_checking: Whether an upload is being checked and stored after a click on Add.
        headers: The headers of the latest upload, read for the header inputs, or none.
    """

    upload_id: int | None = None
    upload_path: Path | None = None
    is_uploading: bool = False
    is_checking: bool = False
    file_name: str = ""
    description: str = ""
    method_display_name: str = ""
    seed_text: str = ""
    headers: list[ie.PredictionHeader] = dc.field(default_factory=list)
    header_texts: dict[str, str] = dc.field(default_factory=dict)
    initial_header_texts: dict[str, str] = dc.field(default_factory=dict)
    differing_header_fields: frozenset[str] = frozenset()


def _make_prediction_format_link_html(text: str) -> str:
    """Make a link to the specification of prediction files, opened in a new tab."""
    return f'<a href="{PREDICTION_FORMAT_URL}" target="_blank" rel="noopener">{text}</a>'


def _make_method_display_name_placeholder(archive: ModelArchive,
                                          headers: T.Sequence[ie.PredictionHeader]) -> str:
    """Make the placeholder of the method display name input for an upload with these headers,
    with the display name that a blank input keeps
    (`ModelArchive.get_inherited_method_display_name`)."""
    return f"blank: {archive.get_inherited_method_display_name(headers) or 'none'}"


def _create_upload_form(archive: ModelArchive,
                        dataset_contexts: T.Mapping[str, DatasetContext],
                        worker: ScoringWorker, get_actor: T.Callable[[], str]) -> None:
    """Create the form for uploading a prediction file or a .zip archive of the files of one
    model.

    The upload is checked and planned (`uploads.plan_upload`), and the user confirms its changes,
    if any (`archive.ModelUpdate.confirmations`). A stored upload opens the page of its model.

    Args:
        get_actor: Returns the name of the signed-in account that can write, or raises
            `ValueError`.
    """
    form = _UploadFormState()

    def remove_pending_upload() -> None:
        if form.upload_path is not None:
            form.upload_path.unlink(missing_ok=True)
            form.upload_path = None

    def set_upload_headers(headers: list[ie.PredictionHeader]) -> None:
        """Fill the header inputs from the headers of an upload, or clear them for none, and
        show the fields that differ among the files of an archive."""
        texts, differing_fields = (format_header_texts(headers) if headers
                                   else ({}, frozenset()))
        form.headers, form.differing_header_fields = headers, differing_fields
        form.initial_header_texts, form.header_texts = texts, dict(texts)
        header_inputs.refresh()

    async def show_upload_headers(upload_path: Path, upload_id: int, file_name: str) -> None:
        """Fill the header inputs from the uploaded file, and show the method display name that
        a blank input keeps. It shows nothing if the headers cannot be read, e.g. of an invalid
        file, since Add then reports why."""
        client = ui.context.client
        try:
            headers = await run.io_bound(read_upload_headers, upload_path, file_name=file_name)
        except (OSError, ValueError):  # Also irap_evaluation.PredictionFormatError.
            return
        # None if the server is stopping.
        if headers is not None and form.upload_id == upload_id and not client.is_deleted:
            set_upload_headers(headers)
            await update_method_display_name_placeholder()

    async def update_method_display_name_placeholder() -> None:
        """Show the method display name that a blank input keeps as the input's placeholder, for
        the edited headers, none if an edit is invalid, since Add then reports why."""
        upload_id, client = form.upload_id, ui.context.client
        try:
            edits = parse_header_edits(form.header_texts, form.initial_header_texts)
            headers = [ie.replace_header_fields(h, **edits) for h in form.headers]
            placeholder = await run.io_bound(_make_method_display_name_placeholder, archive,
                                             headers)
        except ValueError:  # Also irap_evaluation.PredictionFormatError.
            placeholder = ""
        # None if the server is stopping.
        if placeholder is not None and form.upload_id == upload_id and not client.is_deleted:
            set_native_input_placeholder(display_name_input, placeholder)

    async def on_header_text_changed(name: str, text: str) -> None:
        form.header_texts[name] = text
        if form.headers:
            await update_method_display_name_placeholder()

    def update_add_button() -> None:
        set_native_button_enabled(add_button, not (form.is_uploading or form.is_checking))

    async def on_upload_status_changed(status: dict) -> None:
        if status["status"] == "uploading":
            remove_pending_upload()
            form.upload_id, form.is_uploading = status["upload_id"], True
            set_upload_headers([])
            update_add_button()
            set_native_input_placeholder(display_name_input, "")
            set_status(status_label, f"Uploading {status['file_name']}…")
            return
        upload_path = (archive.get_upload_path(status["upload_name"])
                       if status["status"] == "uploaded" else None)
        if status["upload_id"] != form.upload_id:  # A newer upload replaced this one.
            if upload_path is not None:
                upload_path.unlink(missing_ok=True)
            return
        form.is_uploading = False
        update_add_button()
        if upload_path is not None:
            form.upload_path, form.file_name = upload_path, status["file_name"]
            set_status(status_label, f"{form.file_name} is uploaded. Click Add to check and"
                                     f" store it.")
            await show_upload_headers(upload_path, form.upload_id, form.file_name)
        else:
            set_status(status_label, f"The upload failed: {status.get('message', status)}",
                       is_error=True)

    def set_checking(is_checking: bool) -> None:
        form.is_checking = is_checking
        update_add_button()

    async def on_add_clicked() -> None:
        if form.upload_path is None:
            set_status(status_label, "Choose a file first.", is_error=True)
            return
        if not form.upload_path.exists():
            form.upload_path = None
            set_status(status_label, f"{form.file_name} is no longer on the server, since"
                                     f" uploads are removed after"
                                     f" {_ABANDONED_UPLOAD_AGE_S / 3600:g} h. Choose it again.",
                       is_error=True)
            return
        try:
            actor = get_actor()
            seed = parse_seed(form.seed_text)
            header_edits = parse_header_edits(form.header_texts, form.initial_header_texts)
        except ValueError as e:
            set_status(status_label, str(e), is_error=True)
            return
        # The check takes the file, so that a new upload does not remove it.
        upload_path, upload_id, file_name = form.upload_path, form.upload_id, form.file_name
        form.upload_path = None

        client = ui.context.client

        def give_back_upload() -> None:
            # Kept for a retry, e.g. with another seed, unless the page is closed
            # (`remove_pending_upload`) or has a newer upload.
            if form.upload_id == upload_id and not client.is_deleted:
                form.upload_path = upload_path
            else:
                upload_path.unlink(missing_ok=True)

        set_status(status_label, f"Checking {file_name}…")
        set_checking(True)
        submissions = None
        try:
            submissions = await store_model_update(
                functools.partial(plan_upload, archive, dataset_contexts, upload_path,
                                  file_name=file_name,
                                  missing_segment_policy=worker.settings.missing_segment_policy,
                                  seed=seed, description=parse_optional_text(form.description),
                                  method_display_name=parse_optional_text(
                                      form.method_display_name),
                                  header_edits=header_edits),
                "Upload of", archive=archive, worker=worker, submitter=actor,
                status_label=status_label)
        finally:
            if not client.is_deleted:
                set_checking(False)
            if not submissions:  # Refused, cancelled, failed, or the server is stopping.
                give_back_upload()
        if submissions is None or client.is_deleted:  # Refused, or the server is stopping.
            return
        if not submissions:  # Cancelled.
            set_status(status_label, f"{file_name} is not stored.")
            return
        ui.navigate.to(get_model_page_path(submissions[0].model.id, submissions[0].split))

    ui.context.client.on_delete(remove_pending_upload)

    with ui.element("section").classes("panel"):
        ui.label(_UPLOAD_FORM_TITLE).classes("section-title")
        ui.html(f"A {_make_prediction_format_link_html('prediction file')}" + make_code_spans_html(
            " (`.predictions.parquet`), or a `.zip` archive with one file per split of one model."
            " The file header names the dataset, split, method and seed. A file without a seed"
            " needs one in the Seed field. A file of a split that the model already has replaces"
            " its file, which is deleted permanently. An archive is stored only if all its files"
            " are accepted."),
            sanitize=False).classes("muted")
        with ui.element("div").classes("form-row"):
            create_file_upload_input("File", UPLOAD_PATH, ".parquet,.zip",
                                     on_upload_status_changed)
            display_name_input = create_native_input(
                "Method display name", "", lambda v: setattr(form, "method_display_name", v),
                size=30)
            create_native_input("Seed", "", lambda v: setattr(form, "seed_text", v),
                                placeholder="from the file", size=10)
            create_native_input("Description", "", lambda v: setattr(form, "description", v),
                                placeholder="blank: keep the model's", size=40)
            add_button = create_native_button("Add", on_add_clicked)
        status_label = ui.label().classes("muted")

        @ui.refreshable
        def header_inputs() -> None:
            with create_collapsible_panel("Header fields"):
                ui.html(f"The file's {_make_prediction_format_link_html('JSON header')}."
                        f" Unchanged fields keep the file's values. Lists are comma-separated,"
                        f" 'unknown' if unknown, empty for none.",
                        sanitize=False).classes("muted")
                if form.differing_header_fields:
                    differing = ", ".join(f.label.lower() for f in HEADER_FIELDS.values()
                                          if f.name in form.differing_header_fields)
                    ui.label(f"The files differ in {differing}. Left empty, such a field keeps"
                             f" each file's value, and 'none' empties it in all.").classes("error")
                def get_placeholder(name: str) -> str:
                    # An empty input keeps the files' values only if it starts empty
                    # (`parse_header_edits`).
                    return "none" if form.initial_header_texts.get(name) else "from the files"

                with ui.element("div").classes("form-row"):
                    for field in HEADER_FIELDS.values():
                        if not field.is_json:
                            create_native_input(
                                field.label, form.header_texts.get(field.name, ""),
                                functools.partial(on_header_text_changed, field.name),
                                placeholder=get_placeholder(field.name), size=30)
                # Below the others, since they are wider.
                for field in HEADER_FIELDS.values():
                    if field.is_json:
                        create_native_textarea(
                            f"{field.label} (JSON)", form.header_texts.get(field.name, ""),
                            functools.partial(on_header_text_changed, field.name),
                            placeholder=get_placeholder(field.name), num_rows=4,
                            num_columns=60)
        header_inputs()


def _create_baselines_panel(archive: ModelArchive,
                            dataset_contexts: T.Mapping[str, DatasetContext],
                            worker: ScoringWorker, get_actor: T.Callable[[], str],
                            on_added: T.Callable[[], T.Awaitable[None]]) -> None:
    """Create the collapsed panel that adds the baselines of a dataset
    (`baseline_models.prepare_baselines`), or replaces them, after the user confirms the
    replaced files.

    Args:
        get_actor: Returns the name of the signed-in account that can write, or raises
            `ValueError`.
        on_added: Awaited after the baselines are stored, e.g. to show them in the table.
    """
    selected_dataset = next(iter(dataset_contexts), "")

    def set_dataset(name: str) -> None:
        nonlocal selected_dataset
        selected_dataset = name

    async def on_add_clicked() -> None:
        try:
            actor = get_actor()
        except ValueError as e:
            set_status(status_label, str(e), is_error=True)
            return
        context = dataset_contexts[selected_dataset]
        client = ui.context.client
        set_status(status_label, f"Making the baselines of {context.name}…")
        set_native_button_enabled(add_button, False)
        try:
            added = await store_model_updates(
                functools.partial(prepare_baselines, archive, context,
                                  missing_segment_policy=worker.settings.missing_segment_policy),
                lambda _: f"Baselines on {context.name}", archive=archive, worker=worker,
                submitter=actor, status_label=status_label)
        finally:
            if not client.is_deleted:
                set_native_button_enabled(add_button, True)
        if added is None or client.is_deleted:  # Refused, or the server is stopping.
            return
        if not added:  # Cancelled.
            set_status(status_label, "The baselines are not stored.")
            return
        num_models = len({s.model.id for s in added})
        splits = ", ".join(dict.fromkeys(s.split for s in added))
        set_status(status_label, f"Added {num_models} models on the splits {splits}. They are"
                                 f" scored in the background.")
        await on_added()

    with create_collapsible_panel("Add baselines"):
        ui.label(f"Uninformed baselines, made from the class frequencies of the"
                 f" {TRAINING_SPLIT} split without images: {ie.PRIOR_METHOD_NAME} predicts the"
                 f" frequencies as the distribution of every segment, and each of the"
                 f" {NUM_PRIOR_RANDOM_MODELS} {ie.PRIOR_RANDOM_METHOD_NAME} models a class drawn"
                 f" from them. The class pseudo count is {CLASS_PSEUDO_COUNT:g}. They predict"
                 f" the full sets of the labeled splits but {TRAINING_SPLIT}. Adding them again,"
                 f" e.g. after the labels have changed, replaces their files, which are deleted"
                 f" permanently.").classes("muted")
        with ui.element("div").classes("form-row items-center"):
            create_native_select("Dataset", {n: n for n in dataset_contexts}, selected_dataset,
                                 set_dataset)
            add_button = create_native_button("Add", on_add_clicked)
            status_label = ui.label().classes("muted")


@dc.dataclass(frozen=True)
class _ModelsView:
    """What the Models page shows, which its URL keeps.

    Attributes:
        dataset: The shown dataset, or '' for all.
        model_pattern: The regular expression of the shown model labels
            (`select_matching_names`), '' for all.
    """

    dataset: str = ""
    model_pattern: str = ""

    def to_path(self) -> str:
        return get_models_page_path(self.dataset, self.model_pattern)


def _load_groups(archive: ModelArchive,
                 dataset_names: T.Iterable[str]) -> dict[str, list[MethodGroup]]:
    """Load the models of each dataset by method (`summarize_models_by_method`)."""
    models = archive.list_models()
    submissions = archive.list_submissions()
    return {d: summarize_models_by_method([m for m in models if m.dataset == d], submissions)
            for d in dataset_names}


def _list_group_models(dataset_to_groups: T.Mapping[str, T.Iterable[MethodGroup]]
                       ) -> list[ModelSummary]:
    return [m for groups in dataset_to_groups.values() for g in groups for m in g.models]


def _filter_groups(groups: T.Iterable[MethodGroup],
                   shown_labels: T.Collection[str]) -> list[MethodGroup]:
    """Leave out the models whose shown label is not in `shown_labels`, and the methods without
    models left."""
    filtered = (dc.replace(g, models=tuple(m for m in g.models
                                           if m.model.shown_label in shown_labels))
                for g in groups)
    return [g for g in filtered if g.models]


def register_models_pages(archive: ModelArchive,
                          dataset_contexts: T.Mapping[str, DatasetContext],
                          worker: ScoringWorker, sessions: AccountSessions) -> None:
    @app.post(UPLOAD_PATH)
    async def receive_upload(request: Request, file_name: str = "") -> dict:
        # Before the body is read, so that visitors cannot make the server store it.
        try:
            sessions.require_writer_name()
        except ValueError as e:
            raise HTTPException(status_code=403, detail=str(e)) from e
        if int(request.headers.get("content-length", 0)) > MAX_UPLOAD_NUM_BYTES:
            raise HTTPException(status_code=413, detail=_UPLOAD_TOO_LARGE_MESSAGE)
        await run.io_bound(archive.remove_uploads, older_than_s=_ABANDONED_UPLOAD_AGE_S)
        path = archive.make_upload_path(file_name)
        await _write_upload(request, path)
        return {"status": "uploaded", "upload_name": path.name, "file_name": file_name}

    @app.get(PREDICTIONS_DOWNLOAD_PATH)
    def download_predictions(submission_id: int) -> FileResponse:
        try:
            submission = archive.get_submission(submission_id)
        except NotFoundError as e:
            raise HTTPException(status_code=404, detail=str(e)) from e
        return FileResponse(archive.get_predictions_path(submission_id),
                            filename=get_download_file_name(submission),
                            media_type=PARQUET_MEDIA_TYPE)

    @ui.page("/")
    def index_page() -> RedirectResponse:
        return RedirectResponse(SCORES_PAGE_PATH)

    @ui.page(MODELS_PAGE_PATH, title="Models · iRAP evaluation")
    def models_page(dataset: str = "", models: str = "") -> None:
        """
        Args:
            dataset, models: `_ModelsView.dataset` and `model_pattern`.
        """
        account = sessions.get_account()
        if dataset and dataset not in dataset_contexts:
            with create_page_frame(MODELS_PAGE_PATH, account):
                ui.label(f"Unknown dataset {dataset!r}. Datasets:"
                         f" {', '.join(dataset_contexts)}.").classes("error")
            return
        view = _ModelsView(dataset, models)
        # The models of all datasets, loaded again after each change of the view or the archive.
        dataset_to_all_groups = _load_groups(archive, dataset_contexts)

        async def on_view_changed(**changes: str) -> None:
            nonlocal view
            view = dc.replace(view, **changes)
            ui.navigate.history.replace(view.to_path())
            await reload()

        async def reload() -> None:
            """Load the models again, e.g. with a new ensemble, and show them."""
            nonlocal dataset_to_all_groups
            client = ui.context.client
            loaded = await run.io_bound(_load_groups, archive, dataset_contexts)
            if loaded is None or client.is_deleted:  # None if the server is stopping.
                return
            dataset_to_all_groups = loaded
            if form is not None:
                form.set_models(_list_group_models(loaded))
            show_tables.refresh()

        def list_shown_groups() -> dict[str, list[MethodGroup]]:
            """List the models of the shown datasets that the filter matches, by method, without
            the datasets without such models.

            Raises:
                ValueError: See `select_matching_names`.
            """
            matching_labels = select_matching_names(
                view.model_pattern,
                {m.model.shown_label for m in _list_group_models(dataset_to_all_groups)})
            datasets = [view.dataset] if view.dataset else list(dataset_contexts)
            return {d: groups for d in datasets
                    if (groups := _filter_groups(dataset_to_all_groups[d], matching_labels))}

        # Only with a form.
        def check_selected_models() -> None:
            """Show the form's selection in the checkboxes of the tables, after a selection by
            the server."""
            ui.run_javascript(make_check_models_js(form.selected_model_ids))

        def select_shown(is_selected: bool) -> None:
            try:
                dataset_to_groups = list_shown_groups()
            except ValueError:  # Shown instead of the tables.
                return
            form.set_selected([m.model.id for m in _list_group_models(dataset_to_groups)],
                              is_selected)
            check_selected_models()

        @ui.refreshable
        def show_tables() -> None:
            """Show the tables, with checkboxes if there is an ensemble form. A click on a
            checkbox only selects its model in the form, since the checkbox shows it."""
            try:
                dataset_to_groups = list_shown_groups()
            except ValueError as e:
                ui.label(str(e)).classes("error")
                return
            if not dataset_to_groups:
                ui.label("No models match the filter." if view.model_pattern
                         else "No models.").classes("muted")
            for name, groups in dataset_to_groups.items():
                ui.label(name).classes("subsection-title")
                table = ui.html(make_models_table_html(
                    groups, dataset_contexts[name].split_names,
                    selected_model_ids=None if form is None else form.selected_model_ids),
                    sanitize=False).classes("w-full overflow-x-auto")
                if form is not None:
                    table.on("change", lambda e, f=form: f.set_selected([e.args[0]], e.args[1]),
                             js_handler=MODEL_CHECKBOX_CHANGE_HANDLER)

        with create_page_frame(MODELS_PAGE_PATH, account):
            if can_write(account):
                _create_upload_form(archive, dataset_contexts, worker,
                                    sessions.require_writer_name)
            else:
                create_write_permission_panel(account, _UPLOAD_FORM_TITLE,
                                              "upload predictions and create ensembles")
            models_panel = ui.element("section").classes("panel")
            # Below the models, since they are selected first.
            form = (EnsembleForm(archive, dataset_contexts, worker, sessions.require_writer_name,
                                 on_selection_changed=check_selected_models, on_created=reload)
                    if can_write(account) else None)
            if form is not None:
                form.set_models(_list_group_models(dataset_to_all_groups))
                _create_baselines_panel(archive, dataset_contexts, worker,
                                        sessions.require_writer_name, reload)
            with models_panel:
                ui.label("Models").classes("section-title")
                with ui.element("div").classes("form-row"):
                    create_native_select("Dataset", {"": "All", **{n: n for n in dataset_contexts}},
                                         view.dataset, lambda v: on_view_changed(dataset=v))
                    create_native_input("Model filter (regex)", view.model_pattern,
                                        lambda v: on_view_changed(model_pattern=v),
                                        placeholder="all", size=24)
                    if form is not None:
                        # Hidden with the checkboxes while the ensemble form is collapsed.
                        create_native_button("Select shown", lambda: select_shown(True)
                                             ).classes("model-selection")
                        create_native_button("Unselect shown", lambda: select_shown(False)
                                             ).classes("model-selection")
                ui.label(MODELS_TABLE_LEGEND).classes("muted")
                show_tables()
