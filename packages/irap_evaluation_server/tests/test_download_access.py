import contextlib
import sqlite3
from datetime import timedelta

import pytest
from synthetic_vietnam import DATASET

from irap_evaluation_server import download_access
from irap_evaluation_server.accounts import DATABASE_FILE_NAME, SCHEMA_VERSION, AccountStore
from irap_evaluation_server.config import includes_level
from irap_evaluation_server.database import NotFoundError, get_utc_now
from irap_evaluation_server.download_access import DownloadAccessStore

PASSWORD = "a long password"


@pytest.fixture
def accounts(tmp_path):
    store = AccountStore(tmp_path)
    store.register("Admin", PASSWORD)
    store.register("Bob", PASSWORD)
    return store


@pytest.fixture
def store(accounts):
    return DownloadAccessStore(accounts.database_path)


def test_includes_level():
    assert includes_level("full", "standard") and includes_level("full", "full")
    assert includes_level("standard", "standard") and not includes_level("standard", "full")
    assert not includes_level(None, "standard")


def test_accounts_database_of_version_1_is_migrated(tmp_path):
    path = tmp_path / DATABASE_FILE_NAME
    with contextlib.closing(sqlite3.connect(path)) as connection:
        connection.executescript(
            "CREATE TABLE accounts (name TEXT PRIMARY KEY COLLATE NOCASE, password_hash TEXT NOT"
            " NULL, permission TEXT NOT NULL CHECK (permission IN ('view', 'write', 'admin')),"
            " registered_at TEXT NOT NULL);"
            "INSERT INTO accounts VALUES ('Admin', 'x', 'admin', '2026-10-12T10:00:00+00:00');"
            "PRAGMA user_version = 1;")
    accounts = AccountStore(tmp_path)
    assert [a.name for a in accounts.list_accounts()] == ["Admin"]
    with contextlib.closing(sqlite3.connect(path)) as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
    assert DownloadAccessStore(path).list_grants() == []


def test_grants(accounts, store):
    admin, bob = accounts.find_account("Admin"), accounts.find_account("Bob")
    assert store.get_level(None, DATASET) is None
    assert store.get_level(bob, DATASET) is None
    assert store.get_level(admin, DATASET) == "full"  # Without a grant.
    store.set_level("bob", DATASET, "standard", "asked by email", actor="Admin")
    assert store.get_level(bob, DATASET) == "standard"
    assert store.get_level(bob, "iRAP-BH") is None
    [grant] = store.list_grants()
    assert (grant.account_name, grant.level, grant.granted_by) == ("Bob", "standard", "Admin")
    store.set_level("Bob", DATASET, None, "", actor="Admin")
    assert store.get_level(bob, DATASET) is None
    assert [(e.account_name, e.level, e.note) for e in store.list_grant_log()] == [
        ("Bob", None, ""), ("Bob", "standard", "asked by email")]


@pytest.mark.parametrize("account_name, level, actor, error", [
    ("Bob", "standard", "Bob", ValueError),  # Not an admin.
    ("Nobody", "standard", "Admin", NotFoundError),
    ("Bob", "partial", "Admin", ValueError),
])
def test_set_level_refuses(store, account_name, level, actor, error):
    with pytest.raises(error):
        store.set_level(account_name, DATASET, level, "", actor=actor)
    assert store.list_grants() == [] and store.list_grant_log() == []


def test_tokens(store):
    token, record = store.create_token("bob", " laptop ")
    assert (record.account_name, record.label) == ("Bob", "laptop")
    assert record.expires_at - record.created_at == download_access.TOKEN_LIFETIME
    assert store.find_token_account_name(token) == "Bob"
    assert store.find_token_account_name(token + "x") is None
    assert store.list_tokens("Bob") == [record]
    with pytest.raises(NotFoundError):
        store.revoke_token("Admin", record.id)  # Of another account.
    store.revoke_token("Bob", record.id)
    assert store.find_token_account_name(token) is None
    with pytest.raises(ValueError):
        store.create_token("Bob", " ")


def test_tokens_expire(store, monkeypatch):
    token, _ = store.create_token("Bob", "laptop")
    later = get_utc_now() + download_access.TOKEN_LIFETIME + timedelta(seconds=1)
    monkeypatch.setattr(download_access, "get_utc_now", lambda: later)
    assert store.find_token_account_name(token) is None
    assert store.list_tokens("Bob") == []


@pytest.mark.parametrize("new_level, is_token_kept", [
    ("full", True), ("standard", False), (None, False)])
def test_a_lower_level_revokes_the_tokens(store, new_level, is_token_kept):
    store.set_level("Bob", DATASET, "full", "", actor="Admin")
    token, _ = store.create_token("Bob", "laptop")
    store.set_level("Bob", DATASET, new_level, "", actor="Admin")
    assert (store.find_token_account_name(token) == "Bob") == is_token_kept


def test_removing_an_account_removes_its_grants_and_tokens_but_not_the_logs(accounts, store):
    store.set_level("Bob", DATASET, "full", "", actor="Admin")
    token, _ = store.create_token("Bob", "laptop")
    store.log_download("Bob", DATASET, "metadata-full.tar", "GET", None, is_via_token=True)
    accounts.remove_account("Bob", actor="Admin")
    assert store.list_grants() == []
    assert store.find_token_account_name(token) is None
    assert len(store.list_grant_log()) == 1
    assert [s.account_name for s in store.summarize_download_log()] == ["Bob"]


def test_summarize_download_log(store):
    for range_header in (None, "bytes=0-99", "bytes=100-"):
        store.log_download("Bob", DATASET, "frames-val-001-of-001.tar", "GET", range_header,
                           is_via_token=True)
    store.log_download("Bob", DATASET, "metadata-full.tar", "GET", None, is_via_token=False)
    summaries = {s.file: s for s in store.summarize_download_log()}
    assert summaries["frames-val-001-of-001.tar"].num_requests == 3
    assert summaries["metadata-full.tar"].num_requests == 1
