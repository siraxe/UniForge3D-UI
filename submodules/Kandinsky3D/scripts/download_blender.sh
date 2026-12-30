#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DOWNLOAD_DIR="$ROOT_DIR/.local/blender"
VERSION="4.1.1"
URL="https://download.blender.org/release/Blender4.1/blender-${VERSION}-linux-x64.tar.xz"
ARCHIVE_PATH="$DOWNLOAD_DIR/blender-${VERSION}-linux-x64.tar.xz"
TARGET_DIR="$DOWNLOAD_DIR/blender-${VERSION}-linux-x64"

if [[ -x "$TARGET_DIR/blender" ]]; then
    echo "Blender $VERSION is already installed: $TARGET_DIR/blender"
    exit 0
fi

mkdir -p "$DOWNLOAD_DIR"
echo "Downloading Blender $VERSION from $URL"
wget -O "$ARCHIVE_PATH" "$URL"
echo "Extracting Blender $VERSION..."
tar -xf "$ARCHIVE_PATH" -C "$DOWNLOAD_DIR"
rm "$ARCHIVE_PATH"
echo "Blender $VERSION is ready: $TARGET_DIR/blender"
echo "Use it with: python generate_texture.py ... --blender $TARGET_DIR/blender"
