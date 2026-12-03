#!/usr/bin/env bash
# Unpack the four NU-Hive archives from data/raw into data/audio, one folder per hive-day.
# Safe to run again: a folder that already holds its 144 recordings is skipped.
set -eu

HERE="$(cd "$(dirname "$0")/.." && pwd)"

for name in Hive1_31_05_2018 Hive1_12_06_2018 Hive3_14_07_2017 Hive3_28_07_2017; do
  out="$HERE/data/audio/$name"
  mkdir -p "$out"
  if [ "$(find "$out" -name '*.wav' | wc -l | tr -d ' ')" = "144" ]; then
    echo "have  $name"
  else
    bsdtar -xf "$HERE/data/raw/$name.rar" -C "$out"
    echo "done  $name ($(find "$out" -name '*.wav' | wc -l | tr -d ' ') recordings)"
  fi
done