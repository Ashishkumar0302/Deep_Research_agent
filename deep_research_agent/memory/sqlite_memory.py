import sqlite3
from datetime import datetime, timezone
from pathlib import Path


class MemoryStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init()

    def add_run(self, query: str, summary: str) -> None:
        with sqlite3.connect(self.path) as conn:
            conn.execute(
                "insert into research_runs (query, summary, created_at) values (?, ?, ?)",
                (query, summary, datetime.now(timezone.utc).isoformat()),
            )

    def recent(self, limit: int = 5) -> list[tuple[str, str]]:
        with sqlite3.connect(self.path) as conn:
            rows = conn.execute(
                "select query, summary from research_runs order by id desc limit ?",
                (limit,),
            ).fetchall()
        return [(row[0], row[1]) for row in rows]

    def _init(self) -> None:
        with sqlite3.connect(self.path) as conn:
            conn.execute(
                """
                create table if not exists research_runs (
                    id integer primary key autoincrement,
                    query text not null,
                    summary text not null,
                    created_at text not null
                )
                """
            )

