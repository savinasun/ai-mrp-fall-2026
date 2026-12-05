#!/usr/bin/env bash
# Render deck/deck.html to a 16:9 PDF with headless Chrome (links stay clickable).
# Uses $CHROME if set, else macOS Google Chrome, else google-chrome / chromium on PATH.
here="$(cd "$(dirname "$0")" && pwd)"
chrome="${CHROME:-}"
if [ -z "$chrome" ]; then
  for c in "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" \
           google-chrome google-chrome-stable chromium chromium-browser; do
    if [ -x "$c" ] || command -v "$c" >/dev/null 2>&1; then chrome="$c"; break; fi
  done
fi
[ -n "$chrome" ] || { echo "No Chrome/Chromium found; set CHROME=/path/to/chrome"; exit 1; }
out="${1:-$here/../MRP_CNN_vs_ViT_robustness.pdf}"
"$chrome" --headless=new --disable-gpu --no-pdf-header-footer \
  --print-to-pdf="$out" "file://$here/deck.html" >/dev/null 2>&1
[ -s "$out" ] && echo "wrote $out" || { echo "PDF build failed"; exit 1; }
