#!/usr/bin/env bash
# Fetch the RTPTorrent dataset archive.
#
# Default: v1.0 (Zenodo record 3712290, rtp-torrent-v1.zip, 4.14 GB). That is
# the version the MSR 2020 paper cites (DOI 10.5281/zenodo.3712290), so it is
# the version whose published APFD figures the harness is sanity-checked
# against. See the "Dataset version" table in AGENTS.md.
#
# Other releases, for reference:
#   v1.1  record 4046180  rtp-torrent-v11.zip  - file endpoint returns 0 bytes
#   v0.9  record 3610999  package.zip          - works; fallback only
# Pass VERSION=v09 to use the fallback.
#
# Resumable: re-run after an interruption and curl continues (-C -). The loop
# retries because the link is slow enough that mid-transfer stalls happen.
set -u

VERSION="${VERSION:-v1}"
case "$VERSION" in
  v1)
    REC=3712290
    FILE=rtp-torrent-v1.zip
    EXPECTED=4142001889
    MD5=bdcc1b88b1074fd14504d4776aada87f
    DEFAULT_OUT=data/raw/rtp-torrent-v1.zip
    ;;
  v09)
    REC=3610999
    FILE=package.zip
    EXPECTED=4206884269
    MD5=977d338cf061f0a79801f0c9bf942555
    DEFAULT_OUT=data/raw/rtp-torrent-v09.zip
    ;;
  *) echo "unknown VERSION '$VERSION' (expected v1 or v09)" >&2; exit 2 ;;
esac

URL="https://zenodo.org/api/records/${REC}/files/${FILE}/content"
OUT="${1:-$DEFAULT_OUT}"
LOG="${OUT}.log"

mkdir -p "$(dirname "$OUT")"
for attempt in $(seq 1 200); do
  have=$( [ -f "$OUT" ] && wc -c <"$OUT" || echo 0 )
  echo "$(date '+%F %T') attempt ${attempt} (${VERSION}): have ${have} bytes" >>"$LOG"
  curl -L -C - --retry 5 --retry-delay 10 --connect-timeout 60 \
       --speed-time 120 --speed-limit 1024 \
       -o "$OUT" "$URL" >>"$LOG" 2>&1
  size=$( [ -f "$OUT" ] && wc -c <"$OUT" || echo 0 )
  if [ "$size" -ge "$EXPECTED" ]; then
    echo "$(date '+%F %T') complete: ${size} bytes" >>"$LOG"
    got=$(md5 -q "$OUT" 2>/dev/null || md5sum "$OUT" | cut -d' ' -f1)
    if [ "$got" = "$MD5" ]; then echo "md5 OK" >>"$LOG"; else echo "MD5 MISMATCH got=${got}" >>"$LOG"; fi
    unzip -tq "$OUT" >>"$LOG" 2>&1 && echo "zip OK" >>"$LOG" || echo "ZIP CORRUPT" >>"$LOG"
    exit 0
  fi
  sleep 15
done
echo "$(date '+%F %T') gave up" >>"$LOG"
exit 1
