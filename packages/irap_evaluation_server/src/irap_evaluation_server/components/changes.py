"""Running work that a user starts on a page off the event loop, e.g. a change of the archive or
of an account, with refusals shown in a status label."""

import functools
import inspect
import logging
import typing as T

from nicegui import Client, run, ui

from ..accounts import is_admin
from ..archive import (
    ModelArchive,
    ModelUpdate,
    PlannedModelUpdate,
    Submission,
    apply_planned_model_updates,
)
from ..database import NotFoundError
from ..scoring_worker import ScoringWorker
from .account_sessions import AccountSessions
from .confirmation_dialog import confirm_changes
from .native_controls import set_status

_logger = logging.getLogger(__name__)

R = T.TypeVar("R")


def _show_error(status_label: ui.label, text: str) -> None:
    if not status_label.client.is_deleted:
        set_status(status_label, text, is_error=True)


def _show_internal_error(status_label: ui.label, text: str) -> None:
    _show_error(status_label, f"Internal error: {text}. See the server log.")


async def run_in_thread_showing_errors(function: T.Callable[[], R],
                                       status_label: ui.label) -> R | None:
    """Run `function` in a thread, e.g. since it may wait for a database lock or take seconds.
    Show a refusal or an internal error in `status_label`. A `ValueError` is also logged with
    its traceback, since it may come from a bug rather than a refusal.

    Args:
        function: Raises `ValueError` or `database.NotFoundError` if the work is refused.

    Returns:
        The result of `function`, or None if it was refused or the server is stopping.
    """
    try:
        return await run.io_bound(function)
    except NotFoundError as e:
        _show_error(status_label, str(e))
        return None
    except ValueError as e:
        _logger.warning("Refused, or a bug: %s", e, exc_info=True)
        _show_error(status_label, str(e))
        return None
    except Exception as e:
        _show_internal_error(status_label, repr(e))
        raise


async def run_in_process_showing_errors(function: T.Callable[[], R],
                                        status_label: ui.label) -> R | None:
    """Run `function` in a process of `run.cpu_bound`, e.g. since it takes seconds of CPU time,
    which would delay the event loop in a thread. Show an internal error in `status_label`.

    Args:
        function: Pickled for the process, e.g. a `functools.partial` of a module-level
            function.

    Returns:
        The result of `function`, or None if the call was cancelled or the server is stopping.
    """
    try:
        return await run.cpu_bound(function)
    except Exception as e:
        # The text of a `SubprocessException` has the traceback, which the server log shows.
        _show_internal_error(status_label, f"{e.original_type}: {e.original_message}"
                             if isinstance(e, run.SubprocessException) else repr(e))
        raise


async def run_change_in_thread(change: T.Callable[[str], T.Any], get_actor: T.Callable[[], str],
                               status_label: ui.label) -> bool:
    """Run a change with `run_in_thread_showing_errors`. Return whether it was done.

    Args:
        change: Gets the actor. It returns something other than None, and raises `ValueError`
            or `NotFoundError` if the change is refused.
        get_actor: Returns the name of the signed-in account that may make the change, e.g.
            `AccountSessions.require_writer_name`, or raises `ValueError`. It is called on the
            event loop, since the user storage is not available in the thread of the change.
    """
    try:
        actor = get_actor()
    except ValueError as e:
        _show_error(status_label, str(e))
        return False
    return await run_in_thread_showing_errors(functools.partial(change, actor),
                                              status_label) is not None


async def run_admin_change(change: T.Callable[[str], T.Any], sessions: AccountSessions,
                           status_label: ui.label, done_text: str,
                           refresh: T.Callable[[], T.Any]) -> None:
    """Run a change that only admins may make, whose store checks that the signed-in account is
    still an admin when it runs (`run_change_in_thread`). Then show what it changed as it is
    (`refresh`), also after a refused change, or reload the page if the user is no longer an
    admin.

    Args:
        done_text: The status after the change is done.
    """
    is_done = await run_change_in_thread(change, sessions.require_account_name, status_label)
    if status_label.client.is_deleted:
        return
    if not is_admin(sessions.get_account()):
        ui.navigate.reload()
        return
    if is_done:
        set_status(status_label, done_text)
    refresh()


def _apply_and_enqueue(archive: ModelArchive, worker: ScoringWorker,
                       planned: T.Sequence[PlannedModelUpdate],
                       submitter: str) -> list[Submission]:
    submissions = apply_planned_model_updates(archive, planned, submitter=submitter)
    worker.enqueue_submissions(s.id for s in submissions)
    return submissions


async def store_model_updates(plan: T.Callable[[], T.Sequence[PlannedModelUpdate]],
                              make_title: T.Callable[[T.Sequence[ModelUpdate]], str], *,
                              archive: ModelArchive, worker: ScoringWorker, submitter: str,
                              status_label: ui.label) -> list[Submission] | None:
    """Plan model updates, ask the user to confirm their changes, if any
    (`ModelUpdate.confirmations`), then apply them together
    (`archive.apply_planned_model_updates`) and queue the scoring of their new submissions. Plan
    and apply with `run_in_thread_showing_errors`, and discard the updates in any case
    (`PlannedModelUpdate.discard`).

    Args:
        plan: E.g. `baseline_models.prepare_baselines`. Raises `ValueError` if the updates are
            refused.
        make_title: Makes the title of the confirmation dialog from the updates.
        submitter: The name of the signed-in account.

    Returns:
        The new submissions, [] if the user cancelled or closed the page, or None if the updates
        were refused or the server is stopping.
    """
    planned = await run_in_thread_showing_errors(plan, status_label)
    if planned is None:
        return None
    try:
        updates = [p.update for p in planned]
        confirmations = [c for u in updates for c in u.confirmations]
        if status_label.client.is_deleted or (confirmations and not await confirm_changes(
                make_title(updates), confirmations, "Store")):
            return []
        return await run_in_thread_showing_errors(
            functools.partial(_apply_and_enqueue, archive, worker, planned, submitter),
            status_label)
    finally:
        for p in planned:
            p.discard()


async def store_model_update(plan: T.Callable[[], PlannedModelUpdate], title: str, *,
                             archive: ModelArchive, worker: ScoringWorker, submitter: str,
                             status_label: ui.label) -> list[Submission] | None:
    """Store one model update with `store_model_updates`.

    Args:
        plan: E.g. `uploads.plan_upload`. Raises `ValueError` if the update is refused.
        title: The start of the title of the confirmation dialog, e.g. 'Upload of', which the
            label and dataset of the model follow.
    """
    def make_title(updates: T.Sequence[ModelUpdate]) -> str:
        return f"{title} {updates[0].label} on {updates[0].dataset}"

    return await store_model_updates(lambda: [plan()], make_title, archive=archive,
                                     worker=worker, submitter=submitter,
                                     status_label=status_label)


async def load_after_change(load: T.Callable[[], R], missing_path: str,
                            client: Client) -> R | None:
    """Load what a page shows again in a thread after a change, also after a refused one, e.g.
    of something that another user has changed. Go to `missing_path` if it no longer exists.

    Args:
        load: Raises `NotFoundError` if what the page shows no longer exists.
        client: The client of the page.

    Returns:
        The result of `load`, or None if it no longer exists, the page is closed, or the server
        is stopping.
    """
    try:
        loaded = await run.io_bound(load)
    except NotFoundError:  # E.g. deleted by the change or by another user.
        if not client.is_deleted:
            ui.navigate.to(missing_path)
        return None
    return None if client.is_deleted else loaded


async def run_refreshes(refreshes: T.Iterable[T.Callable[[], T.Any]]) -> None:
    """Run the refreshes of the panels of a page in order, awaiting those that return an
    awaitable."""
    for refresh in refreshes:
        if inspect.isawaitable(result := refresh()):
            await result
