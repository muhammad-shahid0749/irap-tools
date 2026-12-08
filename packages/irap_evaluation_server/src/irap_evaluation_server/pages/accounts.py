"""The Accounts page, on which admins change the permissions of the accounts, remove them and
grant dataset downloads (see `accounts` and `download_access`)."""

import html
import typing as T

from nicegui import ui

from ..accounts import PERMISSION_DESCRIPTIONS, PERMISSIONS, Account, is_admin
from ..components.account_sessions import AccountSessions
from ..components.changes import run_admin_change
from ..components.confirmation_dialog import confirm_changes
from ..components.formatting import (
    format_utc_time,
    make_data_click_js_handler,
    make_table_html,
)
from ..components.native_controls import (
    NATIVE_CHOICE_ATTRIBUTES,
    create_native_button,
    create_native_input,
    create_native_select,
)
from ..components.page_frame import create_key_values, create_page_frame
from ..components.routes import ACCOUNTS_PAGE_PATH
from ..config import DOWNLOAD_LEVELS, DownloadLevel
from ..download_access import DownloadAccessStore


def _make_account_row_html(account: Account) -> str:
    name = html.escape(account.name)
    options = "".join(f'<option value="{p}"{" selected" if p == account.permission else ""}>'
                      f"{p}</option>" for p in PERMISSIONS)
    return (f"<tr><td>{name}</td>"
            f'<td><select {NATIVE_CHOICE_ATTRIBUTES} data-permission-of="{name}">{options}</select>'
            f"</td><td>{format_utc_time(account.registered_at)}</td>"
            f'<td><button class="native-control" type="button" data-remove="{name}">Remove'
            f"</button></td></tr>")


def _create_accounts_table(sessions: AccountSessions) -> None:
    """Create the table of the accounts, in which an admin changes them. The store checks that
    the signed-in account is still an admin when a change runs."""
    accounts = sessions.accounts

    @ui.refreshable
    def show_table() -> None:
        # Plain HTML, which a render of the page does not change, so a select keeps the user's
        # choice until the table is refreshed after the change.
        ui.html(make_table_html(["Account", "Permission", "Registered", ""],
                                [_make_account_row_html(a) for a in accounts.list_accounts()]),
                sanitize=False).on(
            "change", lambda e: on_permission_changed(e.args["name"], e.args["permission"]),
            js_handler="(e) => { const select = e.target.closest('[data-permission-of]');"
                       " if (select) emit({name: select.dataset.permissionOf,"
                       " permission: select.value}); }").on(
            "click", lambda e: on_remove_clicked(e.args),
            js_handler=make_data_click_js_handler("data-remove"))

    async def on_permission_changed(name: str, permission: str) -> None:
        await run_admin_change(lambda actor: accounts.set_permission(name, permission, actor),
                               sessions, status_label,
                               f"{name} now has the permission {permission}.",
                               show_table.refresh)

    async def on_remove_clicked(name: str) -> None:
        change = (f"Removes the account {name}, which signs it out. The action log keeps the"
                  f" name. Anyone can register the name again.")
        if await confirm_changes(f"Remove the account {name}", [change], "Remove"):
            await run_admin_change(lambda actor: accounts.remove_account(name, actor), sessions,
                                   status_label, f"Removed the account {name}.",
                                   show_table.refresh)

    show_table()
    status_label = ui.label().classes("muted")


_NO_LEVEL = "none"


def _create_download_grants(sessions: AccountSessions, access: DownloadAccessStore,
                            dataset_to_levels: T.Mapping[str, T.Sequence[DownloadLevel]]) -> None:
    """Create the table of the download grants and the form in which an admin changes one. The
    store checks that the signed-in account is still an admin when a change runs."""
    account_names = [a.name for a in sessions.accounts.list_accounts()]
    form = {"account": account_names[0], "dataset": next(iter(dataset_to_levels)),
            "level": _NO_LEVEL, "note": ""}

    @ui.refreshable
    def show_grants() -> None:
        ui.html(make_table_html(["Account", "Dataset", "Level", "Granted by", "Granted"], [
            f"<tr><td>{html.escape(g.account_name)}</td><td>{html.escape(g.dataset)}</td>"
            f"<td>{g.level}</td><td>{html.escape(g.granted_by)}</td>"
            f"<td>{format_utc_time(g.granted_at)}</td></tr>" for g in access.list_grants()]),
                sanitize=False)

    def set_level(actor: str) -> str:
        level = None if form["level"] == _NO_LEVEL else form["level"]
        if level is not None and level not in dataset_to_levels[form["dataset"]]:
            raise ValueError(f"{form['dataset']} is offered only at the levels"
                             f" {', '.join(dataset_to_levels[form['dataset']])}.")
        access.set_level(form["account"], form["dataset"], level, form["note"].strip(), actor)
        return form["level"]

    async def on_apply() -> None:
        await run_admin_change(set_level, sessions, status_label,
                               f"{form['account']} now has the level {form['level']} of"
                               f" {form['dataset']}.", show_grants.refresh)

    show_grants()
    with ui.element("div").classes("form-row"):
        create_native_select("Account", {n: n for n in account_names}, form["account"],
                             lambda v: form.update(account=v))
        create_native_select("Dataset", {n: n for n in dataset_to_levels}, form["dataset"],
                             lambda v: form.update(dataset=v))
        create_native_select("Level", {_NO_LEVEL: "none (revoke)",
                                       **{level: level for level in DOWNLOAD_LEVELS}},
                             form["level"], lambda v: form.update(level=v))
        create_native_input("Note", "", lambda v: form.update(note=v),
                            placeholder="e.g. approved by the authors on 2026-12-01")
        create_native_button("Apply", on_apply)
    status_label = ui.label().classes("muted")


def register_accounts_page(sessions: AccountSessions, download_access: DownloadAccessStore,
                           dataset_to_levels: T.Mapping[str, T.Sequence[DownloadLevel]]) -> None:
    """
    Args:
        dataset_to_levels: The datasets offered for download, with their levels
            (`config.DatasetConfig.download_levels`).
    """
    @ui.page(ACCOUNTS_PAGE_PATH, title="Accounts · iRAP evaluation")
    def accounts_page() -> None:
        account = sessions.get_account()
        with create_page_frame(ACCOUNTS_PAGE_PATH, account):
            with ui.element("section").classes("panel"):
                ui.label("Accounts").classes("section-title")
                if not is_admin(account):
                    ui.label("Only admins can see the accounts.").classes("error")
                    return
                create_key_values(PERMISSION_DESCRIPTIONS)
                ui.label("A change applies at once, but pages that are open show or hide their"
                         " controls and the action log only after a reload.").classes("muted")
                _create_accounts_table(sessions)
            if dataset_to_levels:
                with ui.element("section").classes("panel"):
                    ui.label("Download access").classes("section-title")
                    ui.label("Admins can download every offered dataset in full. Lowering or"
                             " revoking a level also revokes the account's download tokens."
                             " The Datasets page has the log of the changes.").classes("muted")
                    _create_download_grants(sessions, download_access, dataset_to_levels)
