#!/usr/bin/env bash
#  BOSS AI MODEL V8 — uninstall.sh    Build By Ali Raja
#
#  Removes the venv and (with --purge) this installation's own data.
#  It NEVER removes Ollama, Ollama models, or anything outside this directory.
#  It is not run by the installer.
#
#  Usage: bash uninstall.sh [--purge] [--yes]
. "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

PURGE=0; YES=0
while [ $# -gt 0 ]; do
  case "$1" in
    --purge) PURGE=1 ;;
    --yes|-y) YES=1 ;;
    -h|--help) sed -n '2,10p' "$0" | sed 's/^#//'; exit 0 ;;
    *) die "unknown option: $1" ;;
  esac; shift
done

brand
printf '  %sThis will remove:%s\n' "${C_B}" "${C_0}"
info "the virtual environment at ${VENV}"
info "the pid file"
if [ "$PURGE" -eq 1 ]; then
  warn "--purge: ALSO your config, .env, data/ (memory + VRAM measurements) and logs"
else
  ok "your config, .env, data/ and logs will be KEPT (pass --purge to remove them too)"
fi
printf '\n  %sIt will NOT touch:%s\n' "${C_B}" "${C_0}"
ok "Ollama, or any Ollama model"
ok "your BOSS AI application"
ok "anything outside ${HERE}"
printf '\n'

if [ "$YES" -ne 1 ]; then
  if [ ! -t 0 ]; then die "not an interactive terminal; re-run with --yes if you are sure"; fi
  printf '  %sType exactly "uninstall" to proceed: %s' "${C_Y}" "${C_0}"
  read -r ans
  [ "$ans" = "uninstall" ] || { info "cancelled — nothing was removed"; exit 0; }
fi

if running_pid >/dev/null; then
  info "stopping the service first…"
  bash "${HERE}/stop.sh" || true
fi

if [ "$PURGE" -eq 1 ]; then
  info "taking a final backup before purging…"
  bash "${HERE}/backup.sh" --out "${HOME}/boss-ai-final-backup" >/dev/null 2>&1 \
    && ok "final backup in ${HOME}/boss-ai-final-backup" \
    || warn "the final backup failed; continuing because you asked to purge"
fi

[ -d "$VENV" ] && { rm -rf "$VENV"; ok "venv removed"; } || info "no venv to remove"
rm -f "$PID_FILE"

if [ "$PURGE" -eq 1 ]; then
  for d in logs config; do
    [ -d "${HERE}/${d}" ] && { rm -rf "${HERE:?}/${d}"; ok "${d}/ removed"; }
  done
  # data/ollama-models holds the Ollama models (tens of GB) — never purge it
  if [ -d "${HERE}/data" ]; then
    find "${HERE:?}/data" -mindepth 1 -maxdepth 1 ! -name 'ollama-models' -exec rm -rf {} +
    ok "data/ removed (kept data/ollama-models — your Ollama models)"
  fi
  [ -f "${HERE}/.env" ] && { rm -f "${HERE}/.env"; ok ".env removed"; }
  rm -f "${HERE}/requirements.lock.txt"
fi

printf '\n  %sUninstalled.%s The directory %s still holds the source.\n' "${C_G}${C_B}" "${C_0}" "$HERE"
printf '  Reinstall any time with: bash install.sh\n\n'
