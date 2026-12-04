#!/bin/bash
# Double-click in Finder: serve the gallery locally and open it in the browser.
cd "$(dirname "$0")" || exit 1
PORT=8787
if ! curl -s -o /dev/null -m 1 "http://127.0.0.1:$PORT/gallery/manifest.json"; then
  echo "starting local server on $PORT ..."
  python3 -m http.server "$PORT" >/tmp/parallax-server.log 2>&1 &
  sleep 1.2
fi
open "http://127.0.0.1:$PORT/gallery/"
echo "画廊已打开： http://127.0.0.1:$PORT/gallery/"
echo "（关掉这个窗口不影响；要停服务器： pkill -f 'http.server $PORT'）"
