#!/bin/bash
# Preuzima samo podatke iz originalnog DeepMimic repoa (MIT licenca) u third_party/DeepMimic.
set -e
cd "$(dirname "$(readlink -f "$0")")/.."
DEST=third_party/DeepMimic
if [ ! -d "$DEST" ]; then
  git clone -q --depth 1 --filter=blob:none --sparse https://github.com/xbpeng/DeepMimic.git "$DEST"
fi
git -C "$DEST" sparse-checkout set data/characters data/motions data/controllers data/agents args
echo "DeepMimic podaci: $(git -C "$DEST" log -1 --format='%h %ad' --date=short)"
