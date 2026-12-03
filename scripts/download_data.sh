#!/usr/bin/env bash
# Download the NU-Hive dataset (Zenodo record 2667806, CC BY 4.0) into data/raw
# and check every file against the MD5 checksum published by Zenodo.
# Safe to run again: finished files are skipped and partial files resume.
set -u

HERE="$(cd "$(dirname "$0")/.." && pwd)"
RAW="$HERE/data/raw"
BASE="https://zenodo.org/api/records/2667806/files"
mkdir -p "$RAW"

# name  md5 (from the Zenodo record)
FILES="
state_labels.csv      b9ae1a438fe92f2d59a6f6df2613c560
Documentation.pdf     b7845d57cf3da6c9bcccf78f44f9dc12
Hive1_31_05_2018.rar  834c58cb1e4c9a15a332a16e106bfa11
Hive1_12_06_2018.rar  c04cd7fd310a84f327eb7121e026b40a
Hive3_14_07_2017.rar  c1fc5c4d2e110aa2bc8687393db7d55d
Hive3_28_07_2017.rar  3fe9c0488a2207379f410a81d17c5d18
"

md5_of() {
  if command -v md5sum >/dev/null 2>&1; then md5sum "$1" | cut -d' ' -f1; else md5 -q "$1"; fi
}

fetch() {
  name="$1"; want="$2"
  if [ -f "$RAW/$name" ] && [ "$(md5_of "$RAW/$name")" = "$want" ]; then
    echo "have  $name"; return 0
  fi
  curl -sSL -A "curl" -C - --retry 20 --retry-delay 10 --retry-all-errors \
       -o "$RAW/$name" "$BASE/$name/content"
}

# Download all files at the same time.
while read -r name want; do
  [ -z "$name" ] && continue
  fetch "$name" "$want" &
done <<EOF
$FILES
EOF
wait

# Check every file.
status=0
while read -r name want; do
  [ -z "$name" ] && continue
  got="$(md5_of "$RAW/$name" 2>/dev/null || echo missing)"
  if [ "$got" = "$want" ]; then echo "OK    $name"; else echo "BAD   $name ($got)"; status=1; fi
done <<EOF
$FILES
EOF
exit $status
