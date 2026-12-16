"""The Datasets page: the statistics of the labels of a dataset (`dataset_statistics`), and its
download, with the files that an account may download, its download tokens and, for admins, the
logs. Also the endpoint that Caddy asks before it serves a file of a build (`download_catalog`).
"""

import dataclasses as dc
import html
import typing as T

import irap_evaluation as ie
from fastapi import Request
from fastapi.responses import PlainTextResponse
from irap_data import BH_DATASET_NAME
from irap_data.metadata import is_unlabeled_split
from irap_data.reports.statistics import AttributeDistribution
from nicegui import app, run, ui

from ..accounts import Account, is_admin
from ..components.account_sessions import AccountSessions
from ..components.changes import run_change_in_thread
from ..components.dataset_statistics_html import (
    HIDDEN_VALUE_TEXT,
    SplitSummary,
    make_attribute_overview_html,
    make_attribute_table_html,
    make_class_table_html,
    make_split_table_html,
)
from ..components.formatting import (
    EVALUATION_SET_LABELS,
    format_utc_time,
    make_data_click_js_handler,
    make_link_html,
    make_table_html,
)
from ..components.native_controls import (
    create_native_button,
    create_native_input,
    create_native_select,
    set_status,
)
from ..components.page_frame import create_collapsible_panel, create_page_frame, show_view_error
from ..components.routes import (
    ATTRIBUTE_SORT_PARAMETER,
    DATASETS_PAGE_PATH,
    DOWNLOAD_ACCESS_PATH,
    get_datasets_page_path,
    get_methodology_section_path,
    get_sign_in_page_path,
)
from ..components.row_sorting import SORT_CLICK_JS_HANDLER
from ..components.selectable_rows import create_selectable_rows
from ..components.view_queries import (
    DEFAULT_EVALUATION_SET,
    parse_dataset,
    parse_evaluation_set,
    select_default_split,
)
from ..config import DownloadLevel
from ..dataset_statistics import EvaluationSetStatistics
from ..datasets import DatasetContext
from ..download_access import TOKEN_LIFETIME, DownloadAccessStore, can_see_class_statistics
from ..download_builds import DownloadManifest, format_size
from ..download_catalog import DOWNLOADS_URL_PREFIX, DownloadCatalog, DownloadRefusal, check_level
from ..methodology import EVALUATION_SETS_SECTION

_BEARER_PREFIX = "Bearer "
#: The evaluation sets that the statistics can describe, the shared sets, with their display
#: names, in the order of the select: the default first.
_STATISTICS_SET_OPTIONS = {
    n: EVALUATION_SET_LABELS[n]
    for n in sorted(ie.SHARED_EVALUATION_SET_NAMES, key=lambda n: n != DEFAULT_EVALUATION_SET)}
#: The content of a table while the statistics are loaded.
_LOADING_HTML = '<span class="muted">Loading the statistics…</span>'
#: The split of the statistics of all labeled splits together, if a dataset has several.
_ALL_LABELED_SPLIT = "all labeled"
_OVERVIEW_VIEW = "overview"
#: The views of the attributes of a split, by their names in the URL, with their display names:
#: the default first.
_ATTRIBUTE_VIEW_OPTIONS = {"table": "Table", _OVERVIEW_VIEW: "Class overview"}
_DEFAULT_ATTRIBUTE_VIEW = next(iter(_ATTRIBUTE_VIEW_OPTIONS))


# Download access endpoint #########################################################################

def _find_requester(request: Request, access: DownloadAccessStore,
                    sessions: AccountSessions) -> tuple[Account, bool]:
    """Return the account of a download request, from its token or its session, and whether it
    is from the token.

    Raises:
        DownloadRefusal: Without a valid token or session (401).
    """
    authorization = request.headers.get("authorization")
    if authorization is None:
        if (account := sessions.get_account()) is None:
            raise DownloadRefusal(401, "Sign in, or send a download token in the Authorization"
                                       " header.")
        return account, False
    token = authorization.removeprefix(_BEARER_PREFIX)
    name = None if token == authorization else access.find_token_account_name(token)
    account = None if name is None else sessions.accounts.find_account(name)
    if account is None:
        raise DownloadRefusal(401, "The download token is not valid. It may have expired or"
                                   " been revoked.")
    return account, True


def _register_download_access(catalog: DownloadCatalog, access: DownloadAccessStore,
                              sessions: AccountSessions) -> None:
    @app.get(DOWNLOAD_ACCESS_PATH)
    def check_download_access(request: Request) -> PlainTextResponse:
        """Answer 200 if Caddy may serve the download of the request that it forwards
        (`X-Forwarded-Method`, `X-Forwarded-Uri`), and log it. Otherwise answer with the reason,
        which Caddy passes on."""
        method = request.headers.get("x-forwarded-method", "")
        try:
            dataset, file = catalog.check_request(method,
                                                  request.headers.get("x-forwarded-uri", ""))
            account, is_via_token = _find_requester(request, access, sessions)
            check_level(access.get_level(account, dataset), file)
        except DownloadRefusal as e:
            return PlainTextResponse(str(e), status_code=e.status_code)
        access.log_download(account.name, dataset, file.name, method,
                            request.headers.get("range"), is_via_token=is_via_token)
        return PlainTextResponse("")


# View #############################################################################################

@dc.dataclass(frozen=True)
class _DatasetsView:
    """What the page shows, as in its URL.

    Attributes:
        split: The split of the statistics (`_get_split_members`) of the Attributes table.
        evaluation_set: The shared evaluation set that the statistics describe.
        attribute: The attribute of the Classes table, or '' for the first of the dataset.
        attribute_sort: The order of the rows of the Attributes table (`row_sorting`), or '' for
            the vocabulary order.
        attribute_view: How the attributes are shown, a key of `_ATTRIBUTE_VIEW_OPTIONS`.
    """

    dataset: str
    split: str
    evaluation_set: str
    attribute: str = ""
    attribute_sort: str = ""
    attribute_view: str = _DEFAULT_ATTRIBUTE_VIEW

    def to_path(self) -> str:
        return get_datasets_page_path(
            self.dataset, self.split,
            "" if self.evaluation_set == DEFAULT_EVALUATION_SET else self.evaluation_set,
            self.attribute, self.attribute_sort,
            "" if self.attribute_view == _DEFAULT_ATTRIBUTE_VIEW else self.attribute_view)


def _get_split_members(context: DatasetContext) -> dict[str, tuple[str, ...]]:
    """Map each split of the statistics to the labeled splits whose segments it has: a labeled
    split to itself, and `_ALL_LABELED_SPLIT`, if the dataset has several labeled splits, to all
    of them."""
    split_to_members = {s: (s,) for s in context.labeled_splits}
    if len(split_to_members) > 1:
        split_to_members[_ALL_LABELED_SPLIT] = context.labeled_splits
    return split_to_members


def _has_private_split(context: DatasetContext, splits: T.Iterable[str]) -> bool:
    """Return whether any of the splits is private. A split of the statistics with a private
    member (`_get_split_members`) is private, since its statistics would reveal those of the
    private split by subtraction."""
    return any(map(context.is_private_split, splits))


def _parse_view(query: T.Mapping[str, str],
                dataset_contexts: T.Mapping[str, DatasetContext]) -> _DatasetsView:
    """Parse the view from the query parameters of `_DatasetsView.to_path`. The page checks the
    attribute against the statistics.

    Raises:
        ValueError: For an unknown dataset, a split that is unknown or has no labels, an
            evaluation set that is unknown or not shared, or an unknown view of the attributes.
    """
    dataset = parse_dataset(query, dataset_contexts)
    context = dataset_contexts[dataset]
    if not context.labeled_splits:
        raise ValueError(f"The dataset {dataset!r} has no labeled split.")
    split = query.get("split") or select_default_split(context.labeled_splits)
    if split not in (splits := _get_split_members(context)):
        raise ValueError(f"The dataset {dataset!r} has no labeled split {split!r}. Its labeled"
                         f" splits: {', '.join(splits)}.")
    evaluation_set = parse_evaluation_set(query)
    if evaluation_set not in _STATISTICS_SET_OPTIONS:
        raise ValueError("The statistics are of the full set and the reference set only.")
    attribute_view = query.get("attr_view") or _DEFAULT_ATTRIBUTE_VIEW
    if attribute_view not in _ATTRIBUTE_VIEW_OPTIONS:
        raise ValueError(f"Unknown view of the attributes {attribute_view!r}. The views:"
                         f" {', '.join(_ATTRIBUTE_VIEW_OPTIONS)}.")
    return _DatasetsView(dataset=dataset, split=split, evaluation_set=evaluation_set,
                         attribute=query.get("attr", ""),
                         attribute_sort=query.get(ATTRIBUTE_SORT_PARAMETER, ""),
                         attribute_view=attribute_view)


# Statistics #######################################################################################

@dc.dataclass(frozen=True)
class _LoadedStatistics:
    """The statistics of the evaluation set of a view in each split (`_load_statistics`).

    Attributes:
        split_summaries: Of all splits, and then of `_ALL_LABELED_SPLIT` if the dataset has it.
        split_to_distributions: Split of the statistics (`_get_split_members`) -> attribute -> its
            distribution, of `attributes`.
        attributes: The attributes of the tables: those with a label in at least one split, in
            vocabulary order.
        unlabeled_attributes: The other attributes of the dataset.
    """

    split_summaries: list[SplitSummary]
    split_to_distributions: dict[str, dict[str, AttributeDistribution]]
    attributes: list[str]
    unlabeled_attributes: list[str]


def _count_listed_segments(context: DatasetContext, splits: T.Iterable[str]) -> int:
    """Count the segments of splits in `splits.json`."""
    return sum(len(context.metadata.splits[s]) for s in splits)


def _load_statistics(context: DatasetContext, set_name: str) -> _LoadedStatistics:
    """Load the statistics of an evaluation set of each split of the statistics of a dataset
    (`_get_split_members`). The sets and the statistics are computed on first use."""
    split_to_members = _get_split_members(context)
    split_to_statistics: dict[str, EvaluationSetStatistics] = {
        s: context.get_evaluation_set_statistics(m, set_name)
        for s, m in split_to_members.items()}

    def summarize(split: str, members: tuple[str, ...]) -> SplitSummary:
        num_listed = _count_listed_segments(context, members)
        is_private = _has_private_split(context, members)
        if is_unlabeled_split(split):
            return SplitSummary(split, num_listed, is_private, {}, None)
        set_sizes = [context.count_shared_evaluation_set_segments(s) for s in members]
        return SplitSummary(split, num_listed, is_private,
                            {n: sum(sizes[n] for sizes in set_sizes) for n in set_sizes[0]},
                            split_to_statistics[split])

    # The splits of `splits.json`, and then `_ALL_LABELED_SPLIT`.
    summary_splits = {**{s: (s,) for s in context.split_names}, **split_to_members}
    summaries = [summarize(s, m) for s, m in summary_splits.items()]
    all_attributes = next(iter(split_to_statistics.values())).attribute_to_distribution
    is_labeled = {a: any(st.attribute_to_distribution[a].is_labeled
                         for st in split_to_statistics.values()) for a in all_attributes}
    attributes = [a for a in all_attributes if is_labeled[a]]
    return _LoadedStatistics(
        summaries,
        {s: {a: st.attribute_to_distribution[a] for a in attributes}
         for s, st in split_to_statistics.items()},
        attributes, [a for a in all_attributes if not is_labeled[a]])


def _make_statistics_intro_html() -> str:
    sets_link = make_link_html(get_methodology_section_path(EVALUATION_SETS_SECTION),
                               "evaluation set")
    return (f"The labels of an {sets_link} of each split: the segments that models are scored"
            f" on. The full set has every segment with an image. The reference set leaves out"
            f" those with incomplete context frames, e.g. at the start of a road.")


def _get_split_to_shows_classes(context: DatasetContext,
                                level: DownloadLevel | None) -> dict[str, bool]:
    """Map each split of the statistics (`_get_split_members`) to whether an account with a
    download level may see its class statistics."""
    return {s: can_see_class_statistics(level, _has_private_split(context, m))
            for s, m in _get_split_members(context).items()}


def _make_attributes_title(split: str) -> str:
    return f"Attributes of {'all labeled splits' if split == _ALL_LABELED_SPLIT else split}"


def _make_attribute_hint(attribute_view: str) -> str:
    """Say how to use a view of the attributes (`_ATTRIBUTE_VIEW_OPTIONS`)."""
    view_hint = ("A bar is as long as the share of the labeled segments of the attribute in the"
                 " class. A red 0 is a class without segments."
                 if attribute_view == _OVERVIEW_VIEW
                 else "Hover over a column header for its description.")
    return ("Click an attribute for its classes below, then use the up and down arrow keys for"
            f" the others. {view_hint}")


def _make_hidden_note(hidden_splits: T.Sequence[str]) -> str:
    """Say why the class statistics of some splits are '–', or return '' if none are."""
    if not hidden_splits:
        return ""
    splits = " and ".join(hidden_splits)
    return (f"{HIDDEN_VALUE_TEXT}: the class statistics of the {splits}"
            f" split{'s' if len(hidden_splits) > 1 else ''} are private.")


def _create_statistics(dataset_contexts: T.Mapping[str, DatasetContext], view: _DatasetsView,
                       level: DownloadLevel | None) -> T.Callable[[], T.Awaitable[None]]:
    """Create the panels of the statistics, and return the function that loads and shows them.
    It loads them in a thread, since the first use of an evaluation set computes it.

    Args:
        level: The download level of the account (`DownloadAccessStore.get_level`), which
            decides whether it sees the class statistics of the private splits.
    """
    context = dataset_contexts[view.dataset]
    client = ui.context.client
    split_to_members = _get_split_members(context)
    split_to_shows_classes = _get_split_to_shows_classes(context, level)
    base_split = context.labeled_splits[0]
    loaded: _LoadedStatistics | None = None

    def navigate_to(**changes: str) -> None:
        ui.navigate.to(dc.replace(view, **changes).to_path())

    def on_view_changed(**changes: str) -> None:
        nonlocal view
        view = dc.replace(view, **changes)
        ui.navigate.history.replace(view.to_path())
        if loaded is None:  # `load` shows the view.
            return
        # The browser has already marked a selected attribute (`selectable_rows`).
        if changes.keys() != {"attribute"}:
            show_attributes()
        if "attribute" in changes:
            show_classes.refresh()

    def get_shown_attribute() -> str:
        return view.attribute or loaded.attributes[0]

    def show_attributes() -> None:
        attributes_title.set_text(_make_attributes_title(view.split))
        attribute_hint.set_text(_make_attribute_hint(view.attribute_view))
        if view.attribute_view == _OVERVIEW_VIEW:
            attribute_table.set_content(make_attribute_overview_html(
                loaded.split_to_distributions[view.split], split_to_shows_classes[view.split],
                get_shown_attribute()))
        else:
            attribute_table.set_content(make_attribute_table_html(
                view.split, base_split, loaded.split_to_distributions, split_to_shows_classes,
                view.attribute_sort, get_shown_attribute()))

    @ui.refreshable
    def show_classes() -> None:
        if loaded is None:  # The attribute table says that the statistics are loading.
            return
        attribute = get_shown_attribute()
        ui.label(f"Classes of {attribute}").classes("subsection-title")
        if attribute not in loaded.attributes:
            ui.label(f"The dataset has no attribute {attribute!r}.").classes("error")
            return
        ui.html(make_class_table_html(
            {s: d[attribute] for s, d in loaded.split_to_distributions.items()},
            split_to_shows_classes),
            sanitize=False).classes("w-full overflow-x-auto")
        ui.label("The segments of each class, with their share of the labeled segments of the"
                 " split, and the road sequences that contain the class. A class in few sequences"
                 " has few independent examples, since the segments of a sequence are"
                 " similar.").classes("muted")

    with ui.element("section").classes("panel"):
        ui.label("Dataset statistics").classes("section-title")
        with ui.element("div").classes("form-row"):
            # Another dataset has other splits and attributes.
            create_native_select("Dataset", {n: n for n in dataset_contexts}, view.dataset,
                                 lambda v: navigate_to(dataset=v, split="", attribute="",
                                                       attribute_sort=""))
            create_native_select("Evaluation set", _STATISTICS_SET_OPTIONS, view.evaluation_set,
                                 lambda v: navigate_to(evaluation_set=v))
        ui.html(_make_statistics_intro_html(), sanitize=False).classes("muted")
    with ui.element("section").classes("panel"):
        ui.label("Splits").classes("section-title")
        split_table = ui.html(_LOADING_HTML, sanitize=False).classes("w-full overflow-x-auto")
        ui.label("Road sequences, segments per sequence and road length are of the evaluation"
                 " set. Unlabeled splits have no evaluation set.").classes("muted")
    with ui.element("section").classes("panel"):
        attributes_title = ui.label(_make_attributes_title(view.split)).classes("section-title")
        with ui.element("div").classes("form-row"):
            create_native_select("View", _ATTRIBUTE_VIEW_OPTIONS, view.attribute_view,
                                 lambda v: on_view_changed(attribute_view=v))
            split_options = {s: f"{s} ({_count_listed_segments(context, m)})"
                             for s, m in split_to_members.items()}
            create_native_select("Split", split_options, view.split,
                                 lambda v: on_view_changed(split=v))
        # A click on a header of the table sorts the attributes, and a selected row selects the
        # attribute of the class table.
        attribute_table = create_selectable_rows(
            "data-attribute-row", lambda a: on_view_changed(attribute=a), _LOADING_HTML).on(
            "click", lambda e: on_view_changed(attribute_sort=e.args),
            js_handler=SORT_CLICK_JS_HANDLER)
        attribute_hint = ui.label(_make_attribute_hint(view.attribute_view)).classes("muted")
        # Shown by `load` if there are such attributes.
        unlabeled_attributes_note = ui.label().classes("muted")
        unlabeled_attributes_note.set_visibility(False)
        show_classes()
        if hidden_note := _make_hidden_note([s for s, shows in split_to_shows_classes.items()
                                             if not shows]):
            ui.label(hidden_note).classes("muted")

    async def load() -> None:
        nonlocal loaded
        result = await run.io_bound(_load_statistics, context, view.evaluation_set)
        if result is None or client.is_deleted:  # The server is stopping, or the page is closed.
            return
        loaded = result
        split_table.set_content(make_split_table_html(
            loaded.split_summaries, _STATISTICS_SET_OPTIONS,
            _STATISTICS_SET_OPTIONS[view.evaluation_set]))
        if loaded.unlabeled_attributes:
            unlabeled_attributes_note.set_text(
                f"Not shown, without labels in any split: "
                f"{', '.join(loaded.unlabeled_attributes)}.")
            unlabeled_attributes_note.set_visibility(True)
        show_attributes()
        show_classes.refresh()

    return load


# Download #########################################################################################

def make_download_commands(dataset: str, level: DownloadLevel) -> str:
    """Make the shell commands that download, check and extract the files of a level, with a
    token in `$TOKEN` and the URL list `urls-<level>.txt` of the page."""
    return (f'TOKEN=...   # a download token of your account, see "Download tokens"\n'
            f'aria2c --header="Authorization: Bearer $TOKEN" -c -x4 -i urls-{level}.txt\n'
            f'# or: wget --header="Authorization: Bearer $TOKEN" -c -i urls-{level}.txt\n'
            f"sha256sum -c SHA256SUMS-{level}\n"
            f"mkdir -p {dataset}\n"
            f'for f in $(cut -d" " -f3 SHA256SUMS-{level}); do tar -xf "$f" -C {dataset}; done')


def _get_origin(request: Request, is_served_over_https: bool) -> str:
    """Return the scheme and host of the page as users open it, also behind a proxy."""
    scheme = "https" if is_served_over_https else request.url.scheme
    return f"{scheme}://{request.headers.get('host', request.url.netloc)}"


def _create_dataset_files(manifest: DownloadManifest, level: DownloadLevel, origin: str) -> None:
    files = [f for f in manifest.files if level in f.levels]
    ui.label(f"Your level: {level}, {len(files)} files, {format_size(sum(f.size for f in files))}"
             f" in all. Built {format_utc_time(manifest.created_at)}.").classes("muted")
    ui.html(make_table_html(
        ["File", "Size", "Splits"],
        [f'<tr><td><a href="{DOWNLOADS_URL_PREFIX}/{manifest.dataset}/{f.name}">{f.name}</a>'
         f'</td><td class="number">{format_size(f.size)}</td>'
         f"<td>{html.escape(', '.join(f.splits))}</td></tr>" for f in files],
        number_headers=["Size"]), sanitize=False)
    ui.label(f"URL list, to save as urls-{level}.txt:").classes("subsection-title")
    ui.code("\n".join(f"{origin}{DOWNLOADS_URL_PREFIX}/{manifest.dataset}/{f.name}"
                      for f in files), language="text")
    ui.label("Commands:").classes("subsection-title")
    ui.code(make_download_commands(manifest.dataset, level), language="bash")


def _create_download_panel(dataset: str, account: Account | None, level: DownloadLevel | None,
                           catalog: DownloadCatalog | None, origin: str, page_path: str) -> None:
    """Create the panel of the download of a dataset.

    Args:
        level: The download level of the account.
        page_path: The path of the page, to return to after signing in.
    """
    with ui.element("section").classes("panel"):
        ui.label(f"Download of {dataset}").classes("section-title")
        if catalog is None or dataset not in catalog.offered_datasets:
            ui.label("This server does not offer the dataset for download.").classes("muted")
            return
        if account is None:
            ui.link("Sign in to download the dataset.", get_sign_in_page_path(page_path))
            return
        ui.label("A standard download has the public splits, and a full download also the"
                 " private ones, e.g. test. Extract the files of a level into one directory.")
        if level is None:
            approval = (" The authors of the dataset approve each user first, so give the admin"
                        " your name and affiliation." if dataset == BH_DATASET_NAME else "")
            ui.label(f"Your account cannot download it. Ask an admin for access.{approval}")
            return
        manifest = catalog.get_manifest(dataset)
        if manifest is None:
            ui.label(f"It cannot be downloaded now. {catalog.describe_problem(dataset)}").classes(
                "muted")
            return
        _create_dataset_files(manifest, level, origin)


def _make_token_row_html(token_id: int, label: str, created: str, expires: str) -> str:
    return (f"<tr><td>{html.escape(label)}</td><td>{created}</td><td>{expires}</td>"
            f'<td><button class="native-control" type="button" data-revoke="{token_id}">'
            f"Revoke</button></td></tr>")


def _create_tokens_panel(access: DownloadAccessStore, sessions: AccountSessions,
                         account_name: str) -> None:
    """Create the panel of the download tokens of the signed-in account."""
    with ui.element("section").classes("panel"):
        ui.label("Download tokens").classes("section-title")
        ui.label(f"A token lets command-line tools download what your account may download, for"
                 f" {TOKEN_LIFETIME.days} days. It is shown only once, when it is created.")
        label_value = {"text": ""}

        @ui.refreshable
        def show_tokens() -> None:
            tokens = access.list_tokens(account_name)
            if not tokens:
                ui.label("No tokens.").classes("muted")
                return
            ui.html(make_table_html(["Label", "Created", "Expires", ""], [
                _make_token_row_html(t.id, t.label, format_utc_time(t.created_at),
                                     format_utc_time(t.expires_at)) for t in tokens]),
                    sanitize=False).on("click", lambda e: on_revoke(int(e.args)),
                                       js_handler=make_data_click_js_handler("data-revoke"))

        async def on_revoke(token_id: int) -> None:
            def revoke(actor: str) -> int:
                access.revoke_token(actor, token_id)
                return token_id

            if await run_change_in_thread(revoke, sessions.require_account_name, status_label):
                set_status(status_label, "Revoked the token.")
            show_tokens.refresh()

        async def on_create() -> None:
            created: list[str] = []

            def create(actor: str) -> str:
                token, _ = access.create_token(actor, label_value["text"])
                created.append(token)
                return token

            if await run_change_in_thread(create, sessions.require_account_name, status_label):
                set_status(status_label, "Created a token. Copy it now, it is not shown again:")
                token_code.set_content(created[0])
                token_code.set_visibility(True)
            show_tokens.refresh()

        show_tokens()
        with ui.element("div").classes("form-row"):
            create_native_input("Label", "", lambda v: label_value.update(text=v),
                                placeholder="e.g. lab server")
            create_native_button("Create token", on_create)
        status_label = ui.label().classes("muted")
        token_code = ui.code("", language="text")
        token_code.set_visibility(False)


def _create_log_panels(access: DownloadAccessStore) -> None:
    """Create the panels of the grant log and the download log, for admins."""
    with ui.element("section").classes("panel"):
        ui.label("Grant log").classes("section-title")
        ui.html(make_table_html(["Time", "Account", "Dataset", "Level", "By", "Note"], [
            f"<tr><td>{format_utc_time(e.time)}</td><td>{html.escape(e.account_name)}</td>"
            f"<td>{html.escape(e.dataset)}</td><td>{e.level or 'revoked'}</td>"
            f"<td>{html.escape(e.actor)}</td><td>{html.escape(e.note)}</td></tr>"
            for e in access.list_grant_log()]), sanitize=False)
    with create_collapsible_panel("Download log"):
        ui.label("The requests of each account for each file. A download in several parts, e.g."
                 " resumed or with parallel connections, has several requests.").classes("muted")
        ui.html(make_table_html(["Account", "Dataset", "File", "Requests", "First", "Last"], [
            f"<tr><td>{html.escape(s.account_name)}</td><td>{html.escape(s.dataset)}</td>"
            f'<td>{html.escape(s.file)}</td><td class="number">{s.num_requests}</td>'
            f"<td>{format_utc_time(s.first_time)}</td><td>{format_utc_time(s.last_time)}</td>"
            f"</tr>" for s in access.summarize_download_log()], number_headers=["Requests"]),
                sanitize=False)


# Page #############################################################################################

def register_datasets_page(dataset_contexts: T.Mapping[str, DatasetContext],
                           catalog: DownloadCatalog | None, access: DownloadAccessStore,
                           sessions: AccountSessions, is_served_over_https: bool) -> None:
    """Register the Datasets page and, with a catalog, the endpoint of Caddy.

    Args:
        catalog: The builds, or None if the server has no `downloads_dir`.
        is_served_over_https: `config.ServerConfig.is_served_over_https`, for the URL list.
    """
    if catalog is not None:
        _register_download_access(catalog, access, sessions)

    @ui.page(DATASETS_PAGE_PATH, title="Datasets · iRAP evaluation")
    async def datasets_page(request: Request) -> None:
        account = sessions.get_account()
        with create_page_frame(DATASETS_PAGE_PATH, account):
            try:
                view = _parse_view(request.query_params, dataset_contexts)
            except ValueError as e:
                show_view_error(str(e), DATASETS_PAGE_PATH)
                return
            level = access.get_level(account, view.dataset)
            load_statistics = _create_statistics(dataset_contexts, view, level)
            # Created before the statistics are loaded, so that they do not wait for them.
            _create_download_panel(view.dataset, account, level, catalog,
                                   _get_origin(request, is_served_over_https), view.to_path())
            if account is not None and catalog is not None and catalog.offered_datasets:
                _create_tokens_panel(access, sessions, account.name)
                if is_admin(account):
                    _create_log_panels(access)
        # The page is sent first, since the first use of the evaluation sets of a dataset
        # computes them, which can take longer than NiceGUI waits for a page.
        await ui.context.client.connected()
        await load_statistics()
