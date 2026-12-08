#!/usr/bin/env bash
#  BOSS AI MODEL V8 — status.sh       Build By Ali Raja
#  Models, roles, GPU, queue — and what you may want to pull.
. "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

brand
need_venv

head1 "PROCESS"
if pid="$(running_pid)"; then
  ok "running (pid ${pid})"
  if command -v ps >/dev/null 2>&1; then
    info "$(ps -o etime=,pcpu=,pmem=,rss= -p "$pid" 2>/dev/null | awk '{printf "uptime %s · cpu %s%% · mem %s%% · rss %.0f MB", $1, $2, $3, $4/1024}')"
  fi
else
  bad "not running — start it with: bash start.sh"
fi

BASE="$(api_base)"
info "api: ${BASE}"

if ! H="$(curl -fsS --max-time 8 "${BASE}/health" 2>/dev/null)"; then
  head1 "API"
  bad "the API is not answering on ${BASE}"
  info "if it is running, check: bash logs.sh --server"
  exit 1
fi

head1 "HEALTH"
ST="$(json_get "$H" 'd.get("status")')"
case "$ST" in
  ok)       ok "status: ok" ;;
  degraded) warn "status: DEGRADED" ;;
  *)        bad "status: ${ST:-unknown}" ;;
esac
info "version $(json_get "$H" 'd.get("version")') · uptime $(json_get "$H" 'round(d.get("uptime_s",0))')s · Build By $(json_get "$H" 'd.get("build_by")')"
PROBS="$(json_get "$H" '"; ".join(d["checks"].get("problems") or []) or "none"')"
[ "$PROBS" != "none" ] && bad "problems: ${PROBS}"

head1 "OLLAMA"
if [ "$(json_get "$H" 'd["checks"]["ollama"].get("reachable")')" = "True" ]; then
  ok "reachable at $(json_get "$H" 'd["checks"]["ollama"].get("base_url")') (v$(json_get "$H" 'd["checks"]["ollama"].get("version")'))"
  info "$(json_get "$H" 'd["checks"]["ollama"].get("model_count")') model(s) installed"
  LOADED="$(json_get "$H" '", ".join(d["checks"]["ollama"].get("loaded") or []) or "nothing resident"')"
  info "in VRAM now: ${LOADED}"
else
  bad "NOT reachable: $(json_get "$H" 'd["checks"]["ollama"].get("error","")')"
fi

head1 "GPU"
G="$(api /v1/gpu/leases 2>/dev/null || echo '{}')"
if [ "$(json_get "$G" 'd.get("available")')" = "True" ]; then
  ok "$(json_get "$G" 'd.get("name")')"
  info "VRAM $(json_get "$G" 'd.get("vram_used_mb")') / $(json_get "$G" 'd.get("vram_total_mb")') MB used · $(json_get "$G" 'd.get("vram_free_mb")') free · reserve $(json_get "$G" 'd.get("reserve_mb")') MB"
  info "util $(json_get "$G" 'd.get("utilization_pct")')% · $(json_get "$G" 'd.get("temperature_c")')°C · $(json_get "$G" 'd.get("power_w")')W · compute $(json_get "$G" 'd.get("compute_capability")')"
  info "committed by leases: $(json_get "$G" 'd.get("admitted_vram_mb")') MB · concurrency limit $(json_get "$G" 'd.get("concurrency_limit")')"
  [ "$(json_get "$G" 'd.get("in_oom_cooldown")')" = "True" ] && warn "in OOM cooldown — concurrency temporarily reduced"
  FOREIGN="$(json_get "$G" 'd.get("foreign_vram_mb",0)')"
  [ -n "$FOREIGN" ] && [ "$FOREIGN" != "0" ] && warn "${FOREIGN} MB held by another process (your video system?) — it has priority"
  NL="$(json_get "$G" 'len(d.get("leases") or [])')"
  info "active leases: ${NL:-0}"
  json_get "$G" '"\n".join("    - %s %s %sMB held %ss" % (l["lease_type"], l.get("model") or l["owner"], l["vram_mb"], l["held_for_s"]) for l in (d.get("leases") or []))'
else
  warn "GPU not readable: $(json_get "$G" 'd.get("error","")')"
  info "admission falls back to the concurrency limit only; no VRAM numbers are invented"
fi

head1 "MODEL ROLES"
R="$(api /v1/models/roles 2>/dev/null || echo '{}')"
json_get "$R" '"\n".join("    %-13s %s" % (k, v or "—") for k, v in (d.get("assigned") or {}).items())'
UNFILLED="$(json_get "$R" '", ".join(d.get("unfilled") or []) or "none"')"
if [ "$UNFILLED" = "none" ]; then
  ok "every role is filled"
else
  warn "unfilled: ${UNFILLED}"
  printf '\n  %sIf you want those roles, run one of these YOURSELF.%s\n' "${C_B}" "${C_0}"
  printf '  %sNothing is ever downloaded automatically.%s\n' "${C_D}" "${C_0}"
  json_get "$R" '"\n".join("    %-13s %s" % (k, " | ".join(v)) for k, v in (d.get("pull_suggestions") or {}).items() if v)'
fi

head1 "MODELS"
M="$(api /v1/models 2>/dev/null || echo '{}')"
json_get "$M" '"\n".join("    %-26s %6sB %-9s %7s MB %-9s %s" % (m["name"], m.get("params_b") or "?", m.get("quantization") or "?", m.get("measured_vram_mb") or m.get("est_vram_mb"), "measured" if m.get("measured_vram_mb") else "estimated", ("loaded" if m.get("loaded") else "") + (" SEQ-ONLY" if m.get("sequential_only") else "")) for m in (d.get("data") or []))'

head1 "QUEUE, CACHE, MEMORY"
info "queue: $(json_get "$H" 'd["checks"]["queue"].get("backend")') backend · depth $(json_get "$H" 'd["checks"]["queue"].get("depth")')"
info "cache: $(json_get "$H" 'd["checks"]["cache"].get("backend")') · enabled=$(json_get "$H" 'd["checks"]["cache"].get("enabled")') · semantic=$(json_get "$H" 'd["checks"]["cache"].get("semantic_available")') · hit rate $(json_get "$H" 'd["checks"]["cache"].get("hit_rate")')"
MEMAV="$(json_get "$H" 'd["checks"]["memory"].get("available")')"
if [ "$MEMAV" = "True" ]; then info "memory: on ($(json_get "$H" 'd["checks"]["memory"].get("items","?")') items)"
else info "memory: off — $(json_get "$H" 'd["checks"]["memory"].get("reason","")')"; fi

head1 "AUTOPILOT"
# What the engine is doing without being asked. A chore that has not run is
# the interesting case, so print WHY — usually "the GPU is busy", which is
# the autopilot behaving correctly, not a fault.
AP="$(api /v1/autopilot 2>/dev/null || echo '{}')"
APEN="$(json_get "$AP" 'd.get("enabled")')"
if [ -z "$APEN" ] || [ "$APEN" = "None" ]; then
  warn "no answer from /v1/autopilot (an older build, or the engine is still starting)"
elif [ "$APEN" != "True" ]; then
  warn "off — autopilot.enabled is false in config/settings.yaml"
  info "VRAM stays estimated, and the evaluation waits for you to run eval.sh"
else
  if [ "$(json_get "$AP" 'd.get("gpu_busy")')" = "True" ]; then
    ok "watching · paused right now because the GPU is in use (correct)"
  else
    ok "watching · GPU idle $(json_get "$AP" 'int(d.get("gpu_idle_s") or 0)')s"
  fi
  json_get "$AP" '"\n".join(
    "    %-20s %s" % (
      c["name"].replace("_", " "),
      ("FAILED: " + c["last_error"][:58]) if c.get("last_error")
      else (c.get("skipped_reason") or "has not run yet") if not c["runs"]
      else "ran %dx — %s" % (c["runs"], (
        (c.get("last_result") or {}).get("skipped")
        or (c.get("last_result") or {}).get("verdict")
        or ("measured " + (c.get("last_result") or {})["model"]
            if (c.get("last_result") or {}).get("model") else "")
        or "ok"))
    ) for c in (d.get("chores") or []))'
  printf '\n  %sIt will never pull a model, train, change your routing, or delete%s\n' "${C_D}" "${C_0}"
  printf '  %sanything of yours. Those need your decision.%s\n' "${C_D}" "${C_0}"
fi

head1 "EVALUATION"
# The one question an installer cannot answer. If nobody has ever run it, say
# so here rather than letting "collective mode" look proven because it exists.
if [ -f "${HERE}/eval/report.md" ]; then
  WHEN="$(date -r "${HERE}/eval/report.md" '+%Y-%m-%d %H:%M' 2>/dev/null || echo 'unknown')"
  ok "last run: ${WHEN}"
  VERDICT="$(sed -n '/^## Verdict/,/^---/p' "${HERE}/eval/report.md" 2>/dev/null | grep '^- ' | head -1 | sed 's/^- //')"
  [ -n "$VERDICT" ] && info "${VERDICT:0:160}"
elif [ -f "${HERE}/eval/report.EXAMPLE.md" ]; then
  warn "NEVER RUN on this server — only the shipped example is present"
  info "that example came from a mock where every mode ties; it proves nothing"
  info "run it: bash eval.sh --quick        (a few minutes)"
else
  warn "never run — whether collective mode beats one model is unproven"
  info "run it: bash eval.sh --quick"
fi

head1 "DISCOVERY"
if [ -f "${HERE}/DISCOVERY_REPORT.md" ]; then
  WHEN="$(date -r "${HERE}/DISCOVERY_REPORT.md" '+%Y-%m-%d %H:%M' 2>/dev/null || echo 'unknown')"
  FLAGS="$(grep -c '⚠️' "${HERE}/DISCOVERY_REPORT.md" 2>/dev/null || echo 0)"
  ok "DISCOVERY_REPORT.md · ${WHEN}"
  [ "${FLAGS:-0}" != "0" ] && warn "${FLAGS} item(s) flagged — see its VERDICT section" \
                           || info "nothing flagged"
else
  warn "no DISCOVERY_REPORT.md — run: bash discovery.sh"
fi

head1 "CAPABILITIES"
C="$(api /v1/capabilities 2>/dev/null || echo '{}')"
json_get "$C" '"\n".join("    %-20s %s" % (k, "yes" if v else "no") for k, v in d.items() if isinstance(v, bool))'
info "$(json_get "$C" 'd.get("not_implemented_note","")')"

printf '\n'
