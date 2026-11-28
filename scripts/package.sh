#!/usr/bin/env bash
# Builds the static site and packages it for dropping into a portfolio site.
# Output: release/play-josh-<version>.zip containing a self-contained folder.
set -euo pipefail
cd "$(dirname "$0")/.."
npm run build
VERSION=$(node -p "require('./package.json').version")
rm -rf release && mkdir -p release/play-josh
cp -r dist/. release/play-josh/
cp DEPLOY.md release/play-josh/DEPLOY.md
( cd release && zip -qr "play-josh-$VERSION.zip" play-josh )
du -sh release/play-josh "release/play-josh-$VERSION.zip"
