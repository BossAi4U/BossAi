#!/usr/bin/env bash
#  BOSS AI MODEL V8 — backup.sh       Build By Ali Raja
#  Backs up config, .env, data and measurements. NEVER touches Ollama models.
#  Usage: bash backup.sh [--out DIR] [--keep N]
. "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

OUT="${HERE}/backups"; KEEP=10
while [ $# -gt 0 ]; do
  case "$1" in
    --out) shift; OUT="${1:?}" ;;
    --keep) shift; KEEP="${1:?}" ;;
    -h|--help) sed -n '2,5p' "$0" | sed 's/^#//'; exit 0 ;;
    *) die "unknown option: $1" ;;
  esac; shift
done

brand
TS="$(date -u '+%Y%m%d-%H%M%S')"
mkdir -p "$OUT"
ARCHIVE="${OUT}/boss-ai-backup-${TS}.tar.gz"

info "backing up configuration and data (not models, not the venv)…"
declare -a ITEMS=()
for p in config .env data/vram_measurements.json data/memory.db eval requirements.lock.txt; do
  [ -e "${HERE}/${p}" ] && ITEMS+=("$p")
done
[ ${#ITEMS[@]} -eq 0 ] && die "nothing to back up yet"

tar -czf "$ARCHIVE" -C "$HERE" "${ITEMS[@]}" 2>/dev/null \
  || die "tar failed writing ${ARCHIVE}"
chmod 600 "$ARCHIVE"   # it contains .env
ok "wrote $(basename "$ARCHIVE") ($(du -h "$ARCHIVE" | cut -f1))"
for i in "${ITEMS[@]}"; do info "included: ${i}"; done

printf '\n  %sNOT included, deliberately:%s\n' "${C_B}" "${C_0}"
info "Ollama models — they are large and are not ours to move"
info "the venv — recreate it with: bash install.sh"
info "logs — use logs.sh, or copy logs/ yourself"

# rotate
COUNT="$(find "$OUT" -maxdepth 1 -name 'boss-ai-backup-*.tar.gz' | wc -l)"
if [ "$COUNT" -gt "$KEEP" ]; then
  find "$OUT" -maxdepth 1 -name 'boss-ai-backup-*.tar.gz' -printf '%T@ %p\n' 2>/dev/null \
    | sort -n | head -n -"$KEEP" | cut -d' ' -f2- | while read -r old; do
      info "rotating out $(basename "$old")"
      rm -f "$old"
    done
fi
printf '\n  Restore with: tar -xzf %s -C %s\n\n' "$(basename "$ARCHIVE")" "$HERE"
