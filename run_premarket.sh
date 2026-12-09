#!/bin/bash
# Pre-market alert: post Reversal Watch stocks trading above their bearish Supertrend, and Bullish
# Re-entry stocks more than 2% above yesterday's close, to Slack
# (#claude-messages). Scheduled by crontab (weekdays 9:00 AM; output in .local/run.log):
#   0 9 * * 1-5 /bin/bash /Users/Kowsik/Documents/GitHub/million/run_premarket.sh >> /Users/Kowsik/Documents/GitHub/million/.local/run.log 2>&1

set -u
cd "$(dirname "$0")"
PYTHON=/Library/Frameworks/Python.framework/Versions/3.13/bin/python3

echo "=== $(date '+%Y-%m-%d %H:%M:%S %Z') pre-market ==="
"$PYTHON" premarket_alert.py .local/premarket.slack || exit 1
SLACK_WEBHOOK_URL=$(cat .local/slack_webhook) "$PYTHON" send_alert_slack.py .local/premarket.slack
