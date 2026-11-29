#!/bin/sh
# Prints the Rust version deploy/server.Containerfile builds with, for CI to install.
set -eu
dir=$(dirname "$0")
version=$(sed -n 's#^FROM docker.io/library/rust:\([0-9][0-9.]*\)-.*#\1#p' "$dir/../deploy/server.Containerfile")
[ -n "$version" ] || { echo "no rust:<version> FROM line in deploy/server.Containerfile" >&2; exit 1; }
echo "$version"
