#!/bin/bash
# Fetches only the data of the original DeepMimic repo (MIT license) into third_party/DeepMimic.
# MimicKit data must be downloaded manually (see README.md).
set -e
cd "$(dirname "$(readlink -f "$0")")/.."
DEST=third_party/DeepMimic
if [ ! -d "$DEST" ]; then
  git clone -q --depth 1 --filter=blob:none --sparse https://github.com/xbpeng/DeepMimic.git "$DEST"
fi
git -C "$DEST" sparse-checkout set data/characters data/motions data/controllers data/agents args
echo "DeepMimic data: $(git -C "$DEST" log -1 --format='%h %ad' --date=short)"
if [ ! -f third_party/MimicKit_Data/motions/humanoid/humanoid_backflip.pkl ]; then
  echo "WARNING: third_party/MimicKit_Data is missing; download MimicKit_Data.zip (see README.md)."
fi
