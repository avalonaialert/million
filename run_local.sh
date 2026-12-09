#!/bin/bash
# Local run: download data into data/, regenerate index.html, and post any symbols that newly
# joined a tab to Slack (#claude-messages).
#
# Needs .local/slack_webhook (git-ignored) containing the channel's Slack incoming webhook URL.
# Scheduled by crontab (weekdays 9:45 AM - 3:45 PM; output in .local/run.log):
#   45 9-15 * * 1-5 /bin/bash /Users/Kowsik/Documents/GitHub/million/run_local.sh >> /Users/Kowsik/Documents/GitHub/million/.local/run.log 2>&1

set -u
cd "$(dirname "$0")"
PYTHON=/Library/Frameworks/Python.framework/Versions/3.13/bin/python3
LOCAL=.local
mkdir -p "$LOCAL"

echo "=== $(date '+%Y-%m-%d %H:%M:%S %Z') ==="

"$PYTHON" download_sp500.py --output-dir data > "$LOCAL/download.log" 2>&1 \
  || echo "Some symbols failed to download (see $LOCAL/download.log)"

# The generator only writes alert files when something is new, so clear the last run's.
rm -f "$LOCAL"/alert.*
"$PYTHON" generate_supertrend.py --data-dir data --output index.html --alert-file "$LOCAL/alert.txt" || exit 1

SLACK_WEBHOOK_URL=$(cat "$LOCAL/slack_webhook") "$PYTHON" send_alert_slack.py "$LOCAL/alert.slack"

# Publish index.html and the JSON state to GitHub (force push; see push_outputs.sh).
/bin/bash push_outputs.sh
