"""Spider SQLite database manager."""

from __future__ import annotations

import logging
import os
import sqlite3
import tempfile
import zipfile
from pathlib import Path

logger = logging.getLogger(__name__)

_CACHE_DIR = Path.home() / ".cache" / "benchmark-runner" / "spider-databases"
_SPIDER_ZIP_ID = "1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J"
_GDRIVE_URL = (
    f"https://drive.google.com/uc?export=download&id={_SPIDER_ZIP_ID}&confirm=t"
)


def get_db_path(db_id: str) -> Path | None:
    """Return the path to a Spider SQLite database file, or None if missing."""
    db_dir = _CACHE_DIR / db_id
    db_file = db_dir / f"{db_id}.sqlite"
    if db_file.exists():
        return db_file
    for candidate in db_dir.glob("*.sqlite"):
        return candidate
    return None


def ensure_databases() -> Path:
    """Download and extract Spider databases if not already cached."""
    if _CACHE_DIR.exists() and any(_CACHE_DIR.iterdir()):
        db_count = sum(1 for path in _CACHE_DIR.iterdir() if path.is_dir())
        if db_count > 100:
            logger.info("Spider databases already cached (%d dbs)", db_count)
            return _CACHE_DIR

    logger.info("Downloading Spider databases from Google Drive...")
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)

    import gdown

    with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        gdown.download(id=_SPIDER_ZIP_ID, output=tmp_path, quiet=False)
        _extract_databases(tmp_path)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

    db_count = sum(1 for path in _CACHE_DIR.iterdir() if path.is_dir())
    logger.info("Extracted %d Spider databases to %s", db_count, _CACHE_DIR)
    return _CACHE_DIR


def _extract_databases(zip_path: str) -> None:
    """Extract only the Spider database subtree from the downloaded zip."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            if "/database/" not in member:
                continue
            _, rel_path = member.split("/database/", 1)
            if not rel_path or rel_path.endswith("/"):
                continue
            destination = _CACHE_DIR / rel_path
            destination.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, open(destination, "wb") as dst:
                dst.write(src.read())


def execute_sql(db_path: Path, sql: str, timeout: float = 5.0) -> list[tuple] | None:
    """Execute SQL against a Spider database and return sorted rows or None."""
    connection: sqlite3.Connection | None = None
    try:
        connection = sqlite3.connect(str(db_path))
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute(f"PRAGMA busy_timeout={int(timeout * 1000)}")
        cursor = connection.cursor()
        cursor.execute(sql)
        rows = cursor.fetchall()
        return sorted(rows)
    except Exception as exc:
        logger.debug("SQL execution failed on %s: %s -- %s", db_path.name, sql[:100], exc)
        return None
    finally:
        if connection is not None:
            try:
                connection.close()
            except Exception:
                pass
