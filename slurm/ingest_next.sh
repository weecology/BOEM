#!/bin/bash
# Advance every batched-ingest survey listed below by one stage (scripts/ingest.py next). Run hourly from scrontab:
#   #SCRON --account=ewhite --time=00:30:00 --mem=8G --cpus-per-task=1 --job-name=ingest_next
#   17 * * * * /blue/ewhite/b.weinstein/src/BOEM/.claude/worktrees/batched-ingest/slurm/ingest_next.sh
# Each run appends to ~/logs/ingest_next.log. `next` is idempotent, so overlapping or missed runs are harmless.
set -uo pipefail
cd "$(dirname "$0")/.."
module load globus/3.18.0
for survey in neaq; do
    echo "== $(date -Is) $survey"
    PYTHONPATH=. uv run --no-sync python scripts/ingest.py --survey "$survey" next
done >> /home/b.weinstein/logs/ingest_next.log 2>&1
