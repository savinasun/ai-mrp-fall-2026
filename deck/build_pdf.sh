#!/usr/bin/env bash
# Render deck/deck.html to a 16:9 PDF with headless Chrome (links stay clickable).
here="$(cd "$(dirname "$0")" && pwd)"
chrome="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"
out="${1:-$here/../MRP_CNN_vs_ViT_robustness.pdf}"
"$chrome" --headless=new --disable-gpu --no-pdf-header-footer \
  --print-to-pdf="$out" "file://$here/deck.html" >/dev/null 2>&1
[ -s "$out" ] && echo "wrote $out" || { echo "PDF build failed"; exit 1; }
