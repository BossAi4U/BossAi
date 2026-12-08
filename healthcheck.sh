#!/usr/bin/env bash
#  BOSS AI MODEL V8 — healthcheck.sh  Build By Ali Raja
#  Verifies the engine is ACTUALLY working, with a real inference.
#  Exit 0 = healthy, 1 = degraded, 2 = broken.
#  Usage: bash healthcheck.sh [--quick]   (--quick skips the real inference)
. "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

QUICK=0
[ "${1:-}" = "--quick" ] && QUICK=1

brand
need_venv
BASE="$(api_base)"
FAILED=0; DEGRADED=0

check() { # check <label> <command...>
  local label="$1"; shift
  if out="$("$@" 2>&1)"; then ok "${label}"; [ -n "${VERBOSE:-}" ] && info "$out"; return 0
  else bad "${label}"; printf '      %s\n' "$(printf '%s' "$out" | head -3)"; return 1; fi
}

head1 "1. PROCESS"
if pid="$(running_pid)"; then ok "running (pid ${pid})"
else bad "not running"; FAILED=1; fi

head1 "2. API"
if curl -fsS --max-time 8 "${BASE}/health" >/dev/null 2>&1; then
  ok "answering at ${BASE}"
else
  bad "not answering at ${BASE}"
  printf '\n%sRESULT: BROKEN%s — the API is unreachable. Try: bash logs.sh --server\n\n' "${C_R}${C_B}" "${C_0}"
  exit 2
fi

H="$(curl -fsS --max-time 8 "${BASE}/health")"
ST="$(json_get "$H" 'd.get("status")')"
[ "$ST" = "ok" ] && ok "health: ok" || { warn "health: ${ST}"; DEGRADED=1; }
for p in $(json_get "$H" '" ".join((d["checks"].get("problems") or []))' | tr ' ' '\n'); do
  [ -n "$p" ] && bad "problem: ${p}"
done

head1 "3. AUTH"
if curl -fsS --max-time 5 "${BASE}/v1/models" >/dev/null 2>&1; then
  bad "an UNAUTHENTICATED request to /v1/models succeeded — auth is not enforced"
  FAILED=1
else
  ok "unauthenticated requests are rejected"
fi
if api /v1/models >/dev/null 2>&1; then ok "the API key in .env works"
else bad "the API key in .env is rejected — check BOSS_API_KEYS"; FAILED=1; fi

head1 "4. OLLAMA"
if [ "$(json_get "$H" 'd["checks"]["ollama"].get("reachable")')" = "True" ]; then
  ok "reachable ($(json_get "$H" 'd["checks"]["ollama"].get("model_count")') models)"
  [ "$(json_get "$H" 'd["checks"]["ollama"].get("model_count")')" = "0" ] && { bad "no models installed"; FAILED=1; }
else
  bad "not reachable"; FAILED=1
fi

head1 "5. GPU"
G="$(api /v1/gpu/leases 2>/dev/null || echo '{}')"
if [ "$(json_get "$G" 'd.get("available")')" = "True" ]; then
  ok "readable: $(json_get "$G" 'd.get("vram_free_mb")') MB free of $(json_get "$G" 'd.get("vram_total_mb")')"
  STALE="$(json_get "$G" 'len(d.get("leases") or [])')"
  [ "${STALE:-0}" != "0" ] && warn "${STALE} lease(s) held right now (fine if requests are in flight)"
else
  warn "not readable — admission is concurrency-only: $(json_get "$G" 'd.get("error","")')"
  DEGRADED=1
fi

head1 "6. ROLES"
R="$(api /v1/models/roles 2>/dev/null || echo '{}')"
UNF="$(json_get "$R" '", ".join(d.get("unfilled") or []) or "none"')"
if [ "$UNF" = "none" ]; then ok "all roles filled"
else warn "unfilled roles: ${UNF} (run 'bash status.sh' for the pull commands)"; DEGRADED=1; fi

head1 "7. EVALUATION"
if [ -f "${HERE}/eval/report.md" ]; then
  ok "an evaluation has been run on this server"
else
  warn "no evaluation has ever been run here — 'collective is better' is unproven"
  info "bash eval.sh --quick  (a few minutes, uses the GPU)"
  DEGRADED=1
fi

if [ "$QUICK" -eq 1 ]; then
  printf '\n%s--quick: the real inference test was skipped, so this is NOT a verified health check.%s\n' "${C_Y}" "${C_0}"
else
  head1 "8. REAL INFERENCE  (this is the one that matters)"
  T0=$(date +%s%N)
  if RESP="$(API_TIMEOUT=300 api /v1/collective/chat -X POST \
        -H 'Content-Type: application/json' \
        -d '{"messages":[{"role":"user","content":"Reply with exactly: BOSS_OK"}],"stream":false,"include_trace":true,"use_cache":false}' 2>&1)"; then
    MS=$(( ($(date +%s%N) - T0) / 1000000 ))
    ANS="$(json_get "$RESP" 'd.get("answer","")[:120]')"
    DEG="$(json_get "$RESP" 'd.get("degraded")')"
    USED="$(json_get "$RESP" '", ".join(d.get("models_used") or [])')"
    if [ "$DEG" = "True" ]; then
      bad "the request completed but was DEGRADED"
      info "answer: ${ANS}"
      FAILED=1
    else
      ok "real inference succeeded in ${MS}ms via: ${USED}"
      info "answer: ${ANS}"
      info "path: $(json_get "$RESP" 'd["trace"]["path"]') · class: $(json_get "$RESP" 'd["trace"]["classification"]["request_class"]') · synthesis: $(json_get "$RESP" 'd["trace"]["synthesis"]')"
    fi
  else
    bad "the inference request failed"
    printf '      %s\n' "$(printf '%s' "$RESP" | head -3)"
    FAILED=1
  fi

  head1 "9. LEASES RELEASED"
  G2="$(api /v1/gpu/leases 2>/dev/null || echo '{}')"
  NL="$(json_get "$G2" 'len(d.get("leases") or [])')"
  if [ "${NL:-0}" = "0" ]; then ok "no leases held after the request (nothing leaked)"
  else bad "${NL} lease(s) still held after the request finished — a lease leak"; FAILED=1; fi
fi

printf '\n'
if [ "$FAILED" -eq 1 ]; then
  printf '%sRESULT: BROKEN%s — fix the ✘ items above. See: bash logs.sh --errors\n\n' "${C_R}${C_B}" "${C_0}"
  exit 2
elif [ "$DEGRADED" -eq 1 ]; then
  printf '%sRESULT: DEGRADED%s — it works, but not fully. See the ! items above.\n\n' "${C_Y}${C_B}" "${C_0}"
  exit 1
else
  printf '%sRESULT: HEALTHY%s — verified with a real inference, not just a ping.\n\n' "${C_G}${C_B}" "${C_0}"
  exit 0
fi
