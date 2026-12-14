#!/bin/bash
# push_repo.sh: publish this folder to github.com/Omowuyi/bcm-connectome as one new commit on main.
# Works for the first push and for every update. When the repository already has commits, the new commit is
# placed on top of them (an ordinary fast-forward push, never a force push) and its content is exactly this folder:
# files added here are added, files changed here are changed, files no longer here are removed.
# Uses SSH when this machine has a GitHub SSH key, otherwise HTTPS. Run: bash push_repo.sh
set -e
cd "$(dirname "$0")"
SSH_URL=git@github.com:Omowuyi/bcm-connectome.git
HTTPS_URL=https://github.com/Omowuyi/bcm-connectome.git
URL=${REPO_URL:-}
if [ -z "$URL" ]; then
  if GIT_SSH_COMMAND="ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10" \
     git ls-remote "$SSH_URL" >/dev/null 2>&1; then URL=$SSH_URL; else URL=$HTTPS_URL; fi
fi
echo "remote: $URL"
rm -rf .git
git -c init.defaultBranch=main init -q
git checkout -q -B main 2>/dev/null || true
git remote add origin "$URL"
if git ls-remote --exit-code origin refs/heads/main >/dev/null 2>&1; then
  git fetch -q origin main
  git update-ref refs/heads/main FETCH_HEAD
  echo "on top of: $(git log --oneline -1 main)"
fi
git add -A
if git diff --cached --quiet main -- 2>/dev/null; then
  echo "the repository already matches this folder; nothing to push"
  exit 0
fi
git -c user.name="Omowuyi Olajide" -c user.email="oolajide@ucsd.edu" commit -q \
  -m "Figure scripts, figure outputs and run records as submitted"
git push -u origin main
echo "pushed: $(git log --oneline -1)"
git ls-remote origin refs/heads/main
