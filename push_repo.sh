#!/bin/bash
# push_repo.sh -- laptop (Git Bash or WSL) or crisdsc0: make the git repository and push it to github.com/Omowuyi/bcm-connectome.
# Create the empty repository "bcm-connectome" on GitHub first (no README). Then: bash push_repo.sh
set -e
cd "$(dirname "$0")"
git init -q 2>/dev/null || true
git checkout -q -B main
git add -A
git -c user.name="Omowuyi Olajide" -c user.email="oolajide@ucsd.edu" commit -q -m "Code, run records and figure scripts for the sliding-threshold connectome paper" || echo "nothing new to commit"
git remote remove origin 2>/dev/null || true
git remote add origin https://github.com/Omowuyi/bcm-connectome.git
git push -u origin main
