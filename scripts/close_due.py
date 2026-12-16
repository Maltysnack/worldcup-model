"""Print the seconds to wait before the next closing-price capture, or nothing.

Usage: python3 scripts/close_due.py SECONDS_LEFT [ledger]

SECONDS_LEFT is how long the calling job may still wait. Captures aim for LEAD
before kickoff. A kickoff the job cannot outlast is captured when time runs out,
if that is within WINDOW of kickoff. Stdlib only, so bot.yml can run it before
installing anything.
"""

import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

LEAD = timedelta(minutes=15)
WINDOW = timedelta(minutes=75)  # keep equal to CLOSE_WINDOW in betting/bot.py


def rows(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


def wait(ledger: Path, now: datetime, left: timedelta) -> int | None:
    done = {s["bet_hash"] for s in rows(ledger / "settlements.jsonl")}
    closed = {c["event_id"] for c in rows(ledger / "closing.jsonl")}
    kos = [datetime.fromisoformat(b["kickoff"].replace("Z", "+00:00")) for b in rows(ledger / "bets.jsonl")
           if b["hash"] not in done and b["event_id"] not in closed]
    kos = [ko for ko in kos if now < ko <= now + left + WINDOW]
    if not kos:
        return None
    return max(0, int(min(min(kos) - LEAD - now, left).total_seconds()))


if __name__ == "__main__":
    ledger = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("ledger")
    w = wait(ledger, datetime.now(UTC), timedelta(seconds=int(sys.argv[1])))
    print("" if w is None else w)
