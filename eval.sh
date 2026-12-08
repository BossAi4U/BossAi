#!/usr/bin/env bash
#  BOSS AI MODEL V8 — eval.sh         Build By Ali Raja
#
#  Runs the evaluation harness: does collective mode actually beat one model?
#
#  Usage:
#    bash eval.sh                        everything (61 prompts x 4 modes)
#    bash eval.sh --quick                one prompt per class — a fast sanity run
#    bash eval.sh --adversarial-only     just the traps (fabrication, injection)
#    bash eval.sh --classes coding,math  one or more classes
#    bash eval.sh --modes standard,collective
#    bash eval.sh --ids adv_01,adv_08 -v
#    bash eval.sh --resume               continue an interrupted run
#    bash eval.sh --no-judge             deterministic checks only, no scoring
#
#  Writes eval/results.json and eval/report.md. Read the report's Verdict first.
#
#  This is GPU-heavy and takes a while on a full run. It does not need the
#  service to be running — it drives the engine directly.
. "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

brand
need_venv
load_env

case " $* " in *" --help "*|*" -h "*) sed -n '2,20p' "$0" | sed 's/^#//; s/^ //'; exit 0 ;; esac

if running_pid >/dev/null; then
  warn "the service is running (pid $(running_pid))."
  warn "The eval will compete with it for the GPU, which skews the latency figures."
  if [ -t 0 ]; then
    printf '  %s?%s Stop it first? [Y/n] ' "${C_Y}" "${C_0}"
    read -r a
    if [[ ! "$a" =~ ^[Nn]$ ]]; then
      bash "${HERE}/stop.sh" >/dev/null && ok "service stopped for the eval"
      RESTART_AFTER=1
    fi
  else
    warn "not interactive; continuing with the service running"
  fi
fi

info "starting — read eval/report.md when it finishes"
printf '\n'

cd "$HERE"
set +e
"$VPY" -m eval.run_eval "$@"
RC=$?
set -e

if [ "${RESTART_AFTER:-0}" = "1" ]; then
  printf '\n'
  info "restarting the service"
  bash "${HERE}/start.sh" >/dev/null 2>&1 && ok "service restarted" || warn "could not restart; run: bash start.sh"
fi

printf '\n'
case $RC in
  0) ok "eval complete — eval/report.md" ;;
  2) bad "eval could not run (see the message above)" ;;
  130) warn "interrupted — re-run with --resume to continue" ;;
  *) bad "eval exited with code ${RC}" ;;
esac
printf '\n'
exit $RC
