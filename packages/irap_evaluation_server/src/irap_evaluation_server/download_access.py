"""Who may download which dataset: the grants of the admins, the download tokens of the accounts,
and the logs of the grants and of the downloads, in the accounts database (`accounts`).

An admin grants an account a level of a dataset (`config.DownloadLevel`), and admins have the
full level of every dataset. Command-line tools authenticate with a token
(`Authorization: Bearer <token>`), which is random, valid for `TOKEN_LIFETIME` and stored only
as its SHA-256. Lowering or revoking a grant also revokes the tokens of the account, so that a
token that leaked does not work again after a new grant.
"""

import dataclasses as dc
import hashlib
import secrets
import sqlite3
import typing as T
from datetime import datetime, timedelta
from pathlib import Path

from .accounts import Account, get_account, get_account_changed_by_admin, is_admin
from .config import DOWNLOAD_LEVELS, DownloadLevel, includes_level
from .database import NotFoundError, begin_write, connect, get_utc_now

TOKEN_LIFETIME = timedelta(days=30)
MAX_TOKEN_LABEL_LENGTH = 100


@dc.dataclass(frozen=True)
class DownloadGrant:
    account_name: str
    dataset: str
    level: DownloadLevel
    granted_by: str
    granted_at: datetime


@dc.dataclass(frozen=True)
class GrantLogEntry:
    """
    Attributes:
        level: The new level, or None if the grant was revoked.
        note: Why, e.g. the date of the authors' approval of an iRAP-BH user.
    """

    account_name: str
    dataset: str
    level: DownloadLevel | None
    actor: str
    note: str
    time: datetime


@dc.dataclass(frozen=True)
class DownloadToken:
    """A token of an account, without its secret."""

    id: int
    account_name: str
    label: str
    created_at: datetime
    expires_at: datetime


@dc.dataclass(frozen=True)
class DownloadLogSummary:
    """The logged requests of an account for a file."""

    account_name: str
    dataset: str
    file: str
    num_requests: int
    first_time: datetime
    last_time: datetime


def can_see_class_statistics(level: DownloadLevel | None, is_split_private: bool) -> bool:
    """Return whether an account with a download level of a dataset
    (`DownloadAccessStore.get_level`), or None, can see the class statistics of a split of it on
    the Datasets page: those of a public split, and of a private split with the full level, which
    includes its labels."""
    return not is_split_private or includes_level(level, "full")


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _to_token(row: sqlite3.Row) -> DownloadToken:
    return DownloadToken(id=row["id"], account_name=row["account_name"], label=row["label"],
                         created_at=datetime.fromisoformat(row["created_at"]),
                         expires_at=datetime.fromisoformat(row["expires_at"]))


class DownloadAccessStore:
    """The download tables of the accounts database. Create the `accounts.AccountStore` of the
    database first, which creates or migrates it.

    Each operation opens its own database connection, so the store can be used from several
    threads.
    """

    def __init__(self, database_path: Path):
        self.database_path = database_path

    def get_level(self, account: Account | None, dataset: str) -> DownloadLevel | None:
        """Return the level of a dataset that an account, or a visitor (None), may download:
        'full' for an admin, otherwise that of its grant, or None."""
        if account is None:
            return None
        if is_admin(account):
            return "full"
        with connect(self.database_path) as connection:
            return _get_granted_level(connection, account.name, dataset)

    def list_grants(self) -> list[DownloadGrant]:
        with connect(self.database_path) as connection:
            rows = connection.execute("SELECT * FROM download_grants"
                                      " ORDER BY account_name, dataset").fetchall()
        return [DownloadGrant(account_name=r["account_name"], dataset=r["dataset"],
                              level=r["level"], granted_by=r["granted_by"],
                              granted_at=datetime.fromisoformat(r["granted_at"])) for r in rows]

    def set_level(self, account_name: str, dataset: str, level: DownloadLevel | None, note: str,
                  actor: str) -> None:
        """Grant an account a level of a dataset, or revoke its grant (None), and log it. A
        lower level or a revocation also revokes the tokens of the account.

        Args:
            note: Why, e.g. the date of the authors' approval of an iRAP-BH user.
            actor: The name of the admin who changes it.

        Raises:
            ValueError: If `level` is unknown or `actor` is not an admin, e.g. after another
                admin changed it.
            NotFoundError: If there is no such account.
        """
        if level is not None and level not in DOWNLOAD_LEVELS:
            raise ValueError(f"The level must be one of {DOWNLOAD_LEVELS} or None, got"
                             f" {level!r}.")
        now = get_utc_now().isoformat()
        with begin_write(self.database_path) as connection:
            account_name = get_account_changed_by_admin(
                connection, account_name, actor, refusal="Only admins can grant downloads.").name
            old_level = _get_granted_level(connection, account_name, dataset)
            if level is None:
                connection.execute("DELETE FROM download_grants"
                                   " WHERE account_name = ? AND dataset = ?",
                                   (account_name, dataset))
            else:
                connection.execute(
                    "INSERT INTO download_grants"
                    " (account_name, dataset, level, granted_by, granted_at)"
                    " VALUES (?, ?, ?, ?, ?) ON CONFLICT (account_name, dataset)"
                    " DO UPDATE SET level = excluded.level, granted_by = excluded.granted_by,"
                    " granted_at = excluded.granted_at",
                    (account_name, dataset, level, actor, now))
            if old_level is not None and not includes_level(level, old_level):
                connection.execute("DELETE FROM download_tokens WHERE account_name = ?",
                                   (account_name,))
            connection.execute(
                "INSERT INTO download_grant_log (account_name, dataset, level, actor, note, time)"
                " VALUES (?, ?, ?, ?, ?, ?)", (account_name, dataset, level, actor, note, now))

    def list_grant_log(self) -> list[GrantLogEntry]:
        """Return the log of the grants, the latest first."""
        with connect(self.database_path) as connection:
            rows = connection.execute("SELECT * FROM download_grant_log"
                                      " ORDER BY rowid DESC").fetchall()
        return [GrantLogEntry(account_name=r["account_name"], dataset=r["dataset"],
                              level=r["level"], actor=r["actor"], note=r["note"],
                              time=datetime.fromisoformat(r["time"])) for r in rows]

    def create_token(self, account_name: str, label: str) -> tuple[str, DownloadToken]:
        """Create a download token of an account.

        Returns:
            The token, which is not stored and so cannot be shown again, and its record.

        Raises:
            ValueError: If the label is empty or longer than `MAX_TOKEN_LABEL_LENGTH`.
            NotFoundError: If there is no such account.
        """
        label = label.strip()
        if not label or len(label) > MAX_TOKEN_LABEL_LENGTH:
            raise ValueError(f"A token label must have 1 to {MAX_TOKEN_LABEL_LENGTH} characters.")
        token = secrets.token_urlsafe(32)
        created_at = get_utc_now()
        expires_at = created_at + TOKEN_LIFETIME
        with begin_write(self.database_path) as connection:
            account_name = get_account(connection, account_name).name
            cursor = connection.execute(
                "INSERT INTO download_tokens"
                " (token_sha256, account_name, label, created_at, expires_at)"
                " VALUES (?, ?, ?, ?, ?)",
                (_hash_token(token), account_name, label, created_at.isoformat(),
                 expires_at.isoformat()))
        return token, DownloadToken(id=T.cast(int, cursor.lastrowid), account_name=account_name,
                                    label=label, created_at=created_at, expires_at=expires_at)

    def list_tokens(self, account_name: str) -> list[DownloadToken]:
        """Return the tokens of an account that have not expired, the newest first."""
        with connect(self.database_path) as connection:
            rows = connection.execute(
                "SELECT * FROM download_tokens WHERE account_name = ? AND expires_at > ?"
                " ORDER BY id DESC", (account_name, get_utc_now().isoformat())).fetchall()
        return [_to_token(row) for row in rows]

    def revoke_token(self, account_name: str, token_id: int) -> None:
        """Delete a token of an account. Also delete the expired tokens.

        Raises:
            NotFoundError: If the account has no such token.
        """
        with begin_write(self.database_path) as connection:
            deleted = connection.execute(
                "DELETE FROM download_tokens WHERE id = ? AND account_name = ?",
                (token_id, account_name)).rowcount
            connection.execute("DELETE FROM download_tokens WHERE expires_at <= ?",
                               (get_utc_now().isoformat(),))
        if not deleted:
            raise NotFoundError(f"The account {account_name!r} has no token {token_id}.")

    def find_token_account_name(self, token: str) -> str | None:
        """Return the name of the account of a token, or None if the token is unknown or has
        expired."""
        with connect(self.database_path) as connection:
            row = connection.execute(
                "SELECT account_name FROM download_tokens"
                " WHERE token_sha256 = ? AND expires_at > ?",
                (_hash_token(token), get_utc_now().isoformat())).fetchone()
        return None if row is None else row["account_name"]

    def log_download(self, account_name: str, dataset: str, file: str, method: str,
                     range_header: str | None, is_via_token: bool) -> None:
        """Log an allowed request of a file."""
        with begin_write(self.database_path) as connection:
            connection.execute(
                "INSERT INTO download_log"
                " (account_name, dataset, file, method, range, is_via_token, time)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (account_name, dataset, file, method, range_header, int(is_via_token),
                 get_utc_now().isoformat()))

    def summarize_download_log(self) -> list[DownloadLogSummary]:
        """Return the number of logged requests and their first and last time per account and
        file, the latest first."""
        with connect(self.database_path) as connection:
            rows = connection.execute(
                "SELECT account_name, dataset, file, COUNT(*) AS num_requests,"
                " MIN(time) AS first_time, MAX(time) AS last_time FROM download_log"
                " GROUP BY account_name, dataset, file ORDER BY last_time DESC").fetchall()
        return [DownloadLogSummary(account_name=r["account_name"], dataset=r["dataset"],
                                   file=r["file"], num_requests=r["num_requests"],
                                   first_time=datetime.fromisoformat(r["first_time"]),
                                   last_time=datetime.fromisoformat(r["last_time"]))
                for r in rows]


def _get_granted_level(connection: sqlite3.Connection, account_name: str,
                       dataset: str) -> DownloadLevel | None:
    row = connection.execute(
        "SELECT level FROM download_grants WHERE account_name = ? AND dataset = ?",
        (account_name, dataset)).fetchone()
    return None if row is None else row["level"]
