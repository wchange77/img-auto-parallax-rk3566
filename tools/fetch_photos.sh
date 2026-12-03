#!/usr/bin/env bash
# 24 photos from the upstream repo + 16 from Lorem Picsum = 40
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/gallery/photos"
mkdir -p "$OUT"

REPO="https://raw.githubusercontent.com/antfu/img-auto-parallax/main/docs/public/images"
for n in arch-window bench blossoms bmx-jump boulders canyon chair-window chrome-spheres \
         concrete-tower dolomites-cabin dune-walker fern fuji-street fuji-trains hilltop \
         lantern-alley living-room red-tower sheep stockholm-metro temple-path tokyo-street \
         train-window umbrellas; do
  [ -f "$OUT/$n.jpg" ] || curl -sSL -m 120 -o "$OUT/$n.jpg" "$REPO/$n.jpg"
  echo "repo   $n"
done

i=1
for id in 1015 1016 1018 1020 1024 1025 1036 1039 1043 1050 1060 1067 1074 1084 110 164; do
  name=$(printf 'picsum-%02d' "$i")
  [ -f "$OUT/$name.jpg" ] || curl -sSL -m 120 -o "$OUT/$name.jpg" "https://picsum.photos/id/$id/1600/1067"
  echo "picsum $name <- id $id"
  i=$((i+1))
done
