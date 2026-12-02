"""The dataset downloads: the Downloads page, with the files that an account may download, its
download tokens and, for admins, the logs, and the endpoint that Caddy asks before it serves a
file of a build (`download_catalog`)."""

import html

from fastapi import Request
from fastapi.responses import PlainTextResponse
from irap_data import BH_DATASET_NAME
from nicegui import app, ui

from ..accounts import Account, is_admin
from ..components.account_sessions import AccountSessions
from ..components.changes import run_change_in_thread
from ..components.formatting import format_utc_time, make_data_click_js_handler, make_table_html
from ..components.native_controls import create_native_button, create_native_input, set_status
from ..components.page_frame import create_page_frame
from ..components.routes import DOWNLOAD_ACCESS_PATH, DOWNLOADS_PAGE_PATH, get_sign_in_path
from ..config import DownloadLevel
from ..download_access import TOKEN_LIFETIME, DownloadAccessStore
from ..download_builds import DownloadManifest
from ..download_catalog import DOWNLOADS_URL_PREFIX, DownloadCatalog, DownloadRefusal, check_level

_BEARER_PREFIX = "Bearer "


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


def format_size(num_bytes: int) -> str:
    """Format a file size in SI units, e.g. '8.6 GB'."""
    for unit, factor in (("GB", 1e9), ("MB", 1e6), ("kB", 1e3)):
        if num_bytes >= factor:
            return f"{num_bytes / factor:.1f} {unit}"
    return f"{num_bytes} B"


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


def _create_dataset_panel(dataset: str, account: Account, catalog: DownloadCatalog,
                          access: DownloadAccessStore, origin: str) -> None:
    with ui.element("section").classes("panel"):
        ui.label(dataset).classes("section-title")
        level = access.get_level(account, dataset)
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
    with ui.element("section").classes("panel"):
        ui.label("Download log").classes("section-title")
        ui.label("The requests of each account for each file. A download in several parts, e.g."
                 " resumed or with parallel connections, has several requests.").classes("muted")
        ui.html(make_table_html(["Account", "Dataset", "File", "Requests", "First", "Last"], [
            f"<tr><td>{html.escape(s.account_name)}</td><td>{html.escape(s.dataset)}</td>"
            f'<td>{html.escape(s.file)}</td><td class="number">{s.num_requests}</td>'
            f"<td>{format_utc_time(s.first_time)}</td><td>{format_utc_time(s.last_time)}</td>"
            f"</tr>" for s in access.summarize_download_log()], number_headers=["Requests"]),
                sanitize=False)


def register_downloads(catalog: DownloadCatalog | None, access: DownloadAccessStore,
                       sessions: AccountSessions, is_served_over_https: bool) -> None:
    """Register the Downloads page and, with a catalog, the endpoint of Caddy.

    Args:
        catalog: The builds, or None if the server has no `downloads_dir`.
        is_served_over_https: `config.ServerConfig.is_served_over_https`, for the URL list.
    """
    if catalog is not None:
        _register_download_access(catalog, access, sessions)

    @ui.page(DOWNLOADS_PAGE_PATH, title="Downloads · iRAP evaluation")
    def downloads_page(request: Request) -> None:
        account = sessions.get_account()
        with create_page_frame(DOWNLOADS_PAGE_PATH, account):
            with ui.element("section").classes("panel"):
                ui.label("Dataset downloads").classes("section-title")
                if catalog is None or not catalog.offered_datasets:
                    ui.label("This server offers no datasets for download.").classes("muted")
                    return
                if account is None:
                    ui.link("Sign in to download datasets.", get_sign_in_path(DOWNLOADS_PAGE_PATH))
                    return
                ui.label("A standard download has the public splits, and a full download all"
                         " splits, also the test split, whose labels are otherwise kept unseen."
                         " Extract the files of a level into one directory.")
            origin = _get_origin(request, is_served_over_https)
            for dataset in catalog.offered_datasets:
                _create_dataset_panel(dataset, account, catalog, access, origin)
            _create_tokens_panel(access, sessions, account.name)
            if is_admin(account):
                _create_log_panels(access)
