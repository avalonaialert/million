#!/usr/bin/env python3
"""Post the Slack alert written by generate_supertrend.py --alert-file to a Slack channel.

Usage: send_alert_slack.py SLACK_FILE
  SLACK_FILE         Slack mrkdwn message (ALERT_FILE with a .slack suffix); nothing is
                     sent if it is missing or empty (no new symbols this run).
Environment:
  SLACK_WEBHOOK_URL  incoming webhook for the channel (e.g. #claude-messages)
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request
from pathlib import Path


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    path = Path(sys.argv[1])
    if not path.exists() or not path.read_text(encoding="utf-8").strip():
        print("No new signals; nothing posted to Slack.")
        return 0

    url = os.environ.get("SLACK_WEBHOOK_URL", "").strip()
    if not url:
        print("SLACK_WEBHOOK_URL must be set (as a repository secret).")
        return 1

    payload = {"text": path.read_text(encoding="utf-8"), "unfurl_links": False, "unfurl_media": False}
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        reply = response.read().decode()
    if reply != "ok":
        print(f"Slack rejected the message: {reply}")
        return 1
    print(f"Posted alert to Slack: {path.read_text(encoding='utf-8').splitlines()[0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
