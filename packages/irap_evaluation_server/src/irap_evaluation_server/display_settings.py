"""What the pages show, which admins choose: the main metric and the shown metrics
(`method_ranking.ShownMetrics`).

A metric is shown or hidden by default (`method_ranking.is_shown_by_default`). The database stores
the choices of admins, which override the defaults, so that a metric whose default changes keeps
the choice. Hiding a metric changes only the pages, not the scoring or the downloads, so a metric
that is shown again appears at once. The main metric is `method_ranking.DEFAULT_MAIN_METRIC`
until admins choose another.

The settings are in `display_settings.sqlite3` in the data directory, apart from the archive and
the accounts.
"""

import logging
import sqlite3
from pathlib import Path

from .accounts import AccountStore, is_admin
from .database import Migration, begin_write, connect, initialize_schema
from .method_ranking import DEFAULT_MAIN_METRIC, RANKING_METRIC_NAMES, ShownMetrics

_logger = logging.getLogger(__name__)

DATABASE_FILE_NAME = "display_settings.sqlite3"
#: The version of the database schema (`PRAGMA user_version`). A database of an older version is
#: migrated (`_MIGRATIONS`).
SCHEMA_VERSION = 3


def _replace_hidden_metrics(connection: sqlite3.Connection) -> None:
    """Migrate version 1 to 2: replace the table of the hidden metrics, of which all others were
    shown, by the choices of admins, in which the hidden metrics are hidden."""
    connection.execute("CREATE TABLE metric_choices (metric_name TEXT PRIMARY KEY,"
                       " is_shown INTEGER NOT NULL CHECK (is_shown IN (0, 1)))")
    connection.execute("INSERT INTO metric_choices (metric_name, is_shown)"
                       " SELECT metric_name, 0 FROM hidden_metrics")
    connection.execute("DROP TABLE hidden_metrics")


_MAIN_METRIC_TABLE = """
CREATE TABLE main_metric (
    -- At most one row.
    id INTEGER PRIMARY KEY CHECK (id = 1),
    metric_name TEXT NOT NULL
);
"""


def _add_main_metric(connection: sqlite3.Connection) -> None:
    """Migrate version 2 to 3: add the table of the main metric, empty for the default."""
    connection.execute(_MAIN_METRIC_TABLE)


#: Version v -> the migration from v to v + 1 (`database.initialize_schema`).
_MIGRATIONS: dict[int, Migration] = {1: _replace_hidden_metrics, 2: _add_main_metric}

_SCHEMA = f"""
CREATE TABLE metric_choices (
    metric_name TEXT PRIMARY KEY,
    is_shown INTEGER NOT NULL CHECK (is_shown IN (0, 1))
);
{_MAIN_METRIC_TABLE}"""


def _read_metric_choices(connection: sqlite3.Connection) -> dict[str, bool]:
    return {row["metric_name"]: bool(row["is_shown"]) for row in
            connection.execute("SELECT metric_name, is_shown FROM metric_choices")}


def _read_main_metric(connection: sqlite3.Connection) -> str | None:
    row = connection.execute("SELECT metric_name FROM main_metric").fetchone()
    return None if row is None else row["metric_name"]


def _read_shown_metrics(connection: sqlite3.Connection) -> ShownMetrics:
    return ShownMetrics.from_choices(_read_metric_choices(connection),
                                     _read_main_metric(connection))


class DisplaySettingsStore:
    """The display settings database of a data directory (see the module docstring), created on
    first use.

    Each operation opens its own database connection, so the store can be used from several
    threads.

    Raises:
        ValueError: If the database cannot be migrated to `SCHEMA_VERSION`, or its tables differ
            from those of its version (see `database.initialize_schema`).
    """

    def __init__(self, data_dir: Path, accounts: AccountStore):
        """Args:
            accounts: Whose admins can change the settings.
        """
        self.database_path = data_dir / DATABASE_FILE_NAME
        self.accounts = accounts
        initialize_schema(self.database_path, _SCHEMA, SCHEMA_VERSION, "display settings",
                          _MIGRATIONS)

    def get_metric_choices(self) -> dict[str, bool]:
        """Return metric -> whether admins chose to show it, for the metrics that they chose
        to show or hide. The choices of the main metric and of metrics that are not in
        `RANKING_METRIC_NAMES`, e.g. stored before a library update, are ignored
        (`ShownMetrics.from_choices`)."""
        with connect(self.database_path) as connection:
            return _read_metric_choices(connection)

    def get_main_metric(self) -> str | None:
        """Return the main metric that admins chose, or None if they chose none. One that is not
        in `RANKING_METRIC_NAMES`, e.g. stored before a library update, is ignored
        (`ShownMetrics.from_choices`)."""
        with connect(self.database_path) as connection:
            return _read_main_metric(connection)

    def get_shown_metrics(self) -> ShownMetrics:
        """Return the metrics that the pages show."""
        with connect(self.database_path) as connection:
            return _read_shown_metrics(connection)

    def set_main_metric(self, metric_name: str, actor: str) -> None:
        """Choose the main metric (`ShownMetrics.main_name`), which is then shown whatever the
        choice of showing it. The previous main metric is shown or hidden by its choice again.

        Args:
            actor: The name of the admin who chooses it.

        Raises:
            ValueError: If `actor` is not an admin, e.g. after another admin changed it, or the
                metric is not in `RANKING_METRIC_NAMES`.
        """
        if metric_name not in RANKING_METRIC_NAMES:
            raise ValueError(f"The metric {metric_name!r} cannot be the main metric. Metrics:"
                             f" {', '.join(RANKING_METRIC_NAMES)}.")
        with begin_write(self.database_path) as connection:
            self._check_admin(actor)
            connection.execute("INSERT OR REPLACE INTO main_metric (id, metric_name)"
                               " VALUES (1, ?)", (metric_name,))
        _logger.info("%s chose the main metric %s.", actor, metric_name)

    def set_metric_shown(self, metric_name: str, is_shown: bool, actor: str) -> dict[str, bool]:
        """Show or hide an attribute aggregate, also if this is its default. Changing one metric
        at a time keeps the changes of other metrics, e.g. by another admin meanwhile.

        Args:
            actor: The name of the admin who changes it.

        Returns:
            The choices of the admins after the change (`get_metric_choices`).

        Raises:
            ValueError: If `actor` is not an admin, e.g. after another admin changed it, or the
                metric is not in `RANKING_METRIC_NAMES` or is the main metric.
        """
        if metric_name not in RANKING_METRIC_NAMES:
            raise ValueError(f"Unknown metric {metric_name!r}. Metrics:"
                             f" {', '.join(RANKING_METRIC_NAMES)}.")
        with begin_write(self.database_path) as connection:
            self._check_admin(actor)
            if metric_name == _read_shown_metrics(connection).main_name:
                raise ValueError(f"The main metric {metric_name} is always shown.")
            connection.execute("INSERT OR REPLACE INTO metric_choices (metric_name, is_shown)"
                               " VALUES (?, ?)", (metric_name, int(is_shown)))
            choices = _read_metric_choices(connection)
        _logger.info("%s %s the metric %s.", actor, "showed" if is_shown else "hid", metric_name)
        return choices

    def _check_admin(self, actor: str) -> None:
        """Check that `actor` is an admin, in a write transaction, so that the check is of the
        permission at the write."""
        if not is_admin(self.accounts.find_account(actor)):
            raise ValueError("Only admins can change the display settings.")

    def warn_about_unknown_metrics(self) -> None:
        """Log a warning about a stored main metric or choices of metrics that are not in
        `RANKING_METRIC_NAMES`, which have no effect, e.g. at the start of the server."""
        if unknown := sorted(set(self.get_metric_choices()) - set(RANKING_METRIC_NAMES)):
            _logger.warning("The display settings %s have choices of the unknown metrics [%s],"
                            " which are ignored.", self.database_path, ", ".join(unknown))
        if (main_name := self.get_main_metric()) not in (None, *RANKING_METRIC_NAMES):
            _logger.warning("The main metric %s of the display settings %s is unknown, so the"
                            " main metric is %s.", main_name, self.database_path,
                            DEFAULT_MAIN_METRIC)
