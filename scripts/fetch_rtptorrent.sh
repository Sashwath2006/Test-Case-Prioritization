#!/usr/bin/env bash
# Fetch the RTPTorrent dataset archive (Zenodo record 3610999, v0.9, 4.21 GB).
#
# v1.1 (record 4046180) is the newer release but its file endpoint returns no
# bytes; v0.9 is the version the MSR'20 paper reports, so its numbers are the
# ones AGENTS.md sanity-checks against.
#
# Resumable: re-run after an interruption and curl continues (-C -). The loop
# retries because the link is slow enough that drops are expected.
set -u

REC=3610999
FILE=package.zip
URL="https://zenodo.org/api/records/${REC}/files/${FILE}/content"
OUT="${1:-data/raw/rtp-torrent-v09.zip}"
LOG="${OUT}.log"
EXPECTED=4206884269              # bytes, from the Zenodo API
MD5=977d338cf061f0a79801f0c9bf942555   # ditto; verify before unpacking

mkdir -p "$(dirname "$OUT")"
for attempt in $(seq 1 200); do
  have=$( [ -f "$OUT" ] && wc -c <"$OUT" || echo 0 )
  echo "$(date '+%F %T') attempt ${attempt}: have ${have} bytes" >>"$LOG"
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
