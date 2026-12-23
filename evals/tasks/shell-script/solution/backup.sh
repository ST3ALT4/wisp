#!/bin/sh
set -eu

if [ "$#" -ne 1 ] || [ ! -d "$1" ]; then
    echo "usage: backup.sh DIR (an existing directory)" >&2
    exit 2
fi
dir=${1%/}
tar -czf "$dir.tar.gz" -C "$(dirname -- "$dir")" -- "$(basename -- "$dir")"
echo "$dir.tar.gz"
