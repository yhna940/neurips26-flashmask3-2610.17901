#!/usr/bin/env bash
# Render the Manim scenes: hero_scene.py -> hero.gif, figures.py -> media/<scene>.mp4 and a poster .png.
#
# Manim needs cairo and pango headers, so it runs in a small Docker image
# instead of the project environment. Usage, from the repository root:
#
#     explainer/render_media.sh            # everything
#     explainer/render_media.sh ColumnMask BlockSkip  # only these figure scenes
set -euo pipefail
cd "$(dirname "$0")"
IMAGE=explainer-manim:0.22.1
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  docker build -q -t "$IMAGE" - <<'DOCKERFILE'
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential pkg-config libcairo2-dev libpango1.0-dev ffmpeg fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir manim==0.22.1
WORKDIR /work
DOCKERFILE
fi
SCENES="${*:-hero $(sed -n 's/^class \([A-Za-z0-9]*\)(Scene):.*/\1/p' figures.py | tr '\n' ' ')}"
mkdir -p media
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/work" "$IMAGE" bash -c '
  set -e
  for s in '"$SCENES"'; do
    if [ "$s" = hero ]; then
      manim render -q h -r 960,540 --fps 15 --media_dir /tmp/media --disable_caching --progress_bar none hero_scene.py Hero >/dev/null
      ffmpeg -loglevel error -y -i "$(find /tmp/media -name Hero.mp4 | head -1)" \
        -vf "fps=15,split[a][b];[a]palettegen=max_colors=64:stats_mode=full[p];[b][p]paletteuse=dither=none" hero.gif
    else
      manim render -q h -r 1280,720 --fps 30 --media_dir /tmp/media --disable_caching --progress_bar none figures.py "$s" >/dev/null
      src=$(find /tmp/media -name "$s.mp4" | head -1)
      ffmpeg -loglevel error -y -i "$src" -c:v libx264 -crf 28 -preset slow -pix_fmt yuv420p -movflags +faststart -an "media/$s.mp4"
      ffmpeg -loglevel error -y -sseof -0.1 -i "$src" -frames:v 1 "media/$s.png"
    fi
    echo "rendered $s"
  done
'
ls -l hero.gif media/
