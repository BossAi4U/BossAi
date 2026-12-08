#!/usr/bin/env bash
#  BOSS AI MODEL V8 — update.sh       Build By Ali Raja
#  Backs up, updates dependencies, re-validates, re-runs tests, restarts.
#  Rolls back the dependency set if verification fails.
. "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

brand
need_venv
load_env

head1 "1. BACKUP FIRST"
bash "${HERE}/backup.sh" >/dev/null || die "backup failed — refusing to update"
ok "backup taken"

LOCK_BEFORE="${HERE}/data/requirements.before-update.txt"
"$VPY" -m pip freeze > "$LOCK_BEFORE" 2>/dev/null || true
ok "recorded the current dependency set"

head1 "2. WAS IT RUNNING?"
WAS_RUNNING=0
running_pid >/dev/null && WAS_RUNNING=1
[ "$WAS_RUNNING" -eq 1 ] && info "yes — it will be restarted at the end" || info "no"

head1 "3. UPDATE DEPENDENCIES"
if "$VPY" -m pip install --quiet --upgrade -r "${HERE}/requirements.txt" >>"${LOG_DIR}/update.log" 2>&1; then
  ok "dependencies updated"
else
  bad "the dependency update failed; see logs/update.log"
  die "nothing was restarted. Your previous dependency set is recorded in ${LOCK_BEFORE}"
fi

head1 "4. VERIFY"
if (cd "$HERE" && BOSS_API_KEYS=validate-only "$VPY" -c 'import sys; sys.path.insert(0,"."); import app.main' >/dev/null 2>&1); then
  ok "the application still imports"
else
  bad "the application no longer imports after the update — ROLLING BACK"
  "$VPY" -m pip install --quiet -r "$LOCK_BEFORE" >>"${LOG_DIR}/update.log" 2>&1 || true
  die "rolled back to the previous dependency set. See logs/update.log"
fi

if [ -d "${HERE}/tests" ]; then
  if (cd "$HERE" && "$VPY" -m pytest tests/ -q >>"${LOG_DIR}/update.log" 2>&1); then
    ok "test suite passed"
  else
    bad "the test suite FAILED after the update — ROLLING BACK"
    "$VPY" -m pip install --quiet -r "$LOCK_BEFORE" >>"${LOG_DIR}/update.log" 2>&1 || true
    die "rolled back. See logs/update.log for which tests failed."
  fi
fi

"$VPY" -m pip freeze > "${HERE}/requirements.lock.txt" 2>/dev/null || true

head1 "5. RESTART"
if [ "$WAS_RUNNING" -eq 1 ]; then
  bash "${HERE}/restart.sh"
else
  info "it was not running before, so it was left stopped. Start it with: bash start.sh"
fi
printf '\n  %sUpdate complete and verified.%s\n\n' "${C_G}${C_B}" "${C_0}"
