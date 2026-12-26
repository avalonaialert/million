#!/bin/bash
# Commit the generated page and its JSON state (nothing else) and force push main to GitHub,
# so GitHub always matches this Mac. Called by run_local.sh after each run.

set -u
cd "$(dirname "$0")"
FILES=()
for f in index.html data/signals.json data/alerts_state.json data/slack_state.json data/companies.json data/prob_picks.json data/prob_backtest.json; do
  [ -e "$f" ] && FILES+=("$f")  # slack_state.json only exists after the first run that uses it
done

git add -- "${FILES[@]}"
if git diff --cached --quiet -- "${FILES[@]}"; then
  echo "GitHub: nothing changed in the published files."
  exit 0
fi
# Commit only these paths, even if other changes happen to be staged.
git commit -q -m "Update index.html and data ($(TZ=America/New_York date '+%Y-%m-%d %H:%M %Z'))" -- "${FILES[@]}" || exit 1
# Cron can't read the macOS keychain, so sign in with the token in .local/github_token
# (git-ignored, chmod 600). The token is handed to git by a credential helper, never on the command line.
TOKEN_FILE="$PWD/.local/github_token"
if [ -s "$TOKEN_FILE" ]; then
  AUTH=(-c credential.helper= -c "credential.helper=!f() { echo username=x-access-token; printf 'password=%s\\n' \"\$(tr -d '[:space:]' < '$TOKEN_FILE')\"; }; f")
else
  AUTH=()
fi
git ${AUTH[@]+"${AUTH[@]}"} push -q --force origin main && echo "GitHub: force pushed $(git rev-parse --short HEAD) to main."
