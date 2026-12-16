#!/usr/bin/env bash
# Wait for each upcoming kickoff with an open bet, capture its closing price and
# push it. GitHub drops most scheduled runs, so one run has to wait out the
# evening rather than rely on a cron landing near kickoff.
# Usage: close_watch.sh MAX_SECONDS
set -euo pipefail
max=$1
rc=0
while :; do
  git pull --rebase --quiet
  w=$(python3 scripts/close_due.py $((max - SECONDS)))
  [ -n "$w" ] || break
  echo "next capture in ${w}s"
  sleep "$w"
  rc=0
  uv run worldcup-bot close || rc=$?
  uv run worldcup-verify-ledger
  git add ledger
  if ! git diff --cached --quiet; then
    git commit --quiet -m "bot: close $(date -u +%Y-%m-%dT%H:%MZ)"
    git pull --rebase --quiet
    git push --quiet
  fi
  [ "$SECONDS" -lt "$max" ] || break
  sleep "${RETRY_SECONDS:-240}"  # no price or an API error: try again before kickoff
done
exit "$rc"
