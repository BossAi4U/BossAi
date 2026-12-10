#!/usr/bin/env bash
#  BOSS AI MODEL V2 — diagnose.sh        Build By @Ali
#
#  Collects what is needed to find out why an install, a download or chat is
#  stuck, and prints it as plain text. It only READS: it changes, stops and
#  deletes nothing. Passwords, API keys and tokens are hidden before anything is
#  printed (the .env file is shown by variable NAME only).
#
#  Usage:   bash diagnose.sh            takes about a minute
#           bash diagnose.sh --quick    skips the speed measurements
#  The report is also saved in logs/diagnose-<time>.txt — paste it in the chat.
#
#  Works on its own: it does not need the rest of the project to be healthy.

QUICK=0
[ "${1:-}" = "--quick" ] && QUICK=1

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" 2>/dev/null && pwd)"
P="${BOSS_DIR:-}"
for c in "$P" "$HERE" /workspace/BossAiModel; do
  if [ -n "$c" ] && [ -f "$c/app/main.py" ]; then P="$c"; break; fi
done
[ -f "$P/app/main.py" ] || P=""

sec()  { printf '\n== %s ==\n' "$*"; }
line() { printf '%s\n' "$*"; }
have() { command -v "$1" >/dev/null 2>&1; }
t()    { timeout "$1" "${@:2}" 2>&1; }          # run with a time limit

# Everything printed goes through this. Secrets never reach the screen or the file.
redact() {
  sed -u -E \
    -e 's/(Authorization:[[:space:]]*Bearer[[:space:]]+)[^[:space:]]+/\1<hidden>/Ig' \
    -e 's/(API_?KEYS?[A-Za-z_]*[=:][[:space:]]*"?)[^[:space:]]+/\1<hidden>/Ig' \
    -e 's/((PASSWORD|PASSWD|SECRET|TOKEN|ACCESS_KEY)[A-Za-z_]*"?[[:space:]]*[=:][[:space:]]*"?)[^[:space:]",;]+/\1<hidden>/Ig' \
    -e 's/\b(hf|ghp|gho|ghs|github_pat|sk)[-_][A-Za-z0-9_-]{16,}/<secret>/g' \
    -e 's/eyJ[A-Za-z0-9_.-]{20,}/<secret>/g' \
    -e 's#https?://[A-Za-z0-9-]+\.trycloudflare\.com#https://<tunnel>.trycloudflare.com#g'
}

OLD=0
mark() {   # mark <what it does> <file> <text only the new code has>
  if grep -q -- "$3" "$P/$2" 2>/dev/null; then
    line "  yes   $1"
  else
    line "  NO    $1   <- old code"
    OLD=$((OLD + 1))
  fi
}

rx() { sed 's/:/ /' /proc/net/dev 2>/dev/null | awk 'NR>2 && $1!="lo"{s+=$2} END{printf "%d", s}'; }

report() {
  line "BOSS AI diagnose · $(date '+%Y-%m-%d %H:%M:%S %Z') · host $(hostname 2>/dev/null)"
  line "project folder: ${P:-NOT FOUND (run this from the project folder, or: BOSS_DIR=/path bash diagnose.sh)}"

  sec "1. Which code runs here (are the fixes in?)"
  if [ -n "$P" ]; then
    mark "a stalled download resumes by itself"             _common.sh          "fetch_resume()"
    mark "progress shows minutes while pip works"           _common.sh          "with_heartbeat()"
    mark "git can no longer hang for ever"                  _common.sh          "git_net()"
    mark "Stop ends the whole install (process group)"      app/video_setup.py  "_STOP_GRACE_S"
    mark "a chat model bigger than one card uses several"   app/resource_manager.py "spread over"
    mark "a chat model already loaded is not counted twice" app/resource_manager.py "resident_probe"
    mark "every GPU answers chat at the same time"          app/resource_manager.py "_committed_per_card"
    mark "a thinking model cannot answer empty"             app/ollama_client.py "ThinkStripper"
    mark "chat can hand over files and ZIPs"                app/deliverables.py "FILES_NOTE"
    mark "a ComfyUI node that gained inputs still works"    app/multimodal/comfyui_client.py "_fill_missing_inputs"
    mark "LTX-2.5 listed on the Models page"                config/model_catalog.json "ltx25-video"
    mark "install output shown while it runs"               install.sh          "sed -u"
    if have git && [ -d "$P/.git" ]; then
      line "  git: $(git -C "$P" log -1 --format='%h %ad %s' --date=short 2>/dev/null | cut -c1-100)"
    fi
  fi

  sec "2. Machine"
  line "  cpu cores: $(nproc 2>/dev/null)   $(free -g 2>/dev/null | awk '/Mem:/{printf "RAM %s GB total, %s GB available", $2, $7}')"
  df -h "${P:-/workspace}" 2>/dev/null
  NGPU=0
  if have nvidia-smi; then
    t 20 nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu,temperature.gpu --format=csv
    NGPU="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ')"
    line "  GPUs this machine shows to the program: ${NGPU}"
  else
    line "  nvidia-smi: not found"
  fi

  sec "3. Settings (.env: names only, secrets hidden)"
  if [ -f "$P/.env" ]; then
    line "  names: $(grep -E '^[A-Za-z_][A-Za-z0-9_]*=' "$P/.env" | cut -d= -f1 | tr '\n' ' ')"
    for k in BOSS_VIDEO_CARDS BOSS_GPU_INDEX BOSS_GPU_ENABLED OLLAMA_MODELS BOSS_SERVER_PORT; do
      v="$(grep -E "^${k}=" "$P/.env" | tail -1 | cut -d= -f2-)"
      [ -n "$v" ] && line "  ${k}=${v}"
    done
    if grep -qE '^HF_TOKEN=.+' "$P/.env"; then line "  Hugging Face token is set"; else line "  Hugging Face token is NOT set"; fi
  else
    line "  no .env file"
  fi

  sec "4. Internet  (HTTP code, connect time, total time)"
  for u in https://github.com https://huggingface.co https://download.pytorch.org/whl/cu128/ https://ollama.com https://pypi.org/simple/pip/; do
    printf '  %-46s ' "$u"
    timeout 20 curl -s -o /dev/null -L -m 15 -w '%{http_code}  connect %{time_connect}s  total %{time_total}s\n' "$u" 2>/dev/null \
      || echo "NO ANSWER within 15 s"
  done
  printf '  %-46s ' "git over github.com (ComfyUI)"
  if have git; then
    s=$SECONDS
    if timeout 30 git ls-remote https://github.com/comfyanonymous/ComfyUI.git HEAD >/dev/null 2>&1; then
      echo "ok in $((SECONDS - s)) s"
    else
      echo "FAILED or slower than 30 s"
    fi
  else
    echo "git is not installed"
  fi
  if [ "$QUICK" -eq 0 ]; then
    for spec in "Hugging Face|https://huggingface.co/openai-community/gpt2/resolve/main/model.safetensors" \
                "Cloudflare|https://speed.cloudflare.com/__down?bytes=20000000"; do
      name="${spec%%|*}"; url="${spec#*|}"
      sp="$(timeout 40 curl -s -L -r 0-20000000 -o /dev/null -m 35 -w '%{speed_download}' "$url" 2>/dev/null)"
      printf '  download speed from %-14s %s\n' "${name}:" "$(awk -v s="${sp:-0}" 'BEGIN{printf "%.1f MB/s", s/1048576}')"
    done
  fi

  sec "5. Install and download programs running now"
  line "  (pid, parent, seconds running, state, cpu %, command)"
  ps -eo pid,ppid,etimes,stat,pcpu,args 2>/dev/null \
    | grep -E 'video\.sh|ltx\.sh|s2v\.sh|animate\.sh|studio|install\.sh|vast_setup|ollama|pip |git |git-remote|curl |wget|comfyui|uvicorn|app\.main|cloudflared|watchdog' \
    | grep -v -E 'grep|diagnose' | cut -c1-210
  RUNNING="$(ps -eo args 2>/dev/null | grep -cE '(video|ltx|s2v|animate|studio|studio_best)\.sh setup')"
  line "  setups running: ${RUNNING:-0}"

  sec "6. Is anything downloading right now?"
  RXMBS=""
  if [ "$QUICK" -eq 0 ]; then
    r1="$(rx)"; sleep 10; r2="$(rx)"
    RXMBS="$(awk -v a="${r1:-0}" -v b="${r2:-0}" 'BEGIN{printf "%.2f", (b-a)/10/1048576}')"
    line "  network received over 10 s: ${RXMBS} MB/s"
  fi
  if [ -n "$P" ]; then
    find "$P/comfyui" "$P/data" -name '*.part' -printf '  partial download: %s bytes  %p\n' 2>/dev/null | head -10
    for d in comfyui/venv comfyui/ComfyUI comfyui/ComfyUI.tmp; do
      [ -e "$P/$d" ] && line "  size of $d: $(du -sh "$P/$d" 2>/dev/null | cut -f1)"
    done
    line "  size of /tmp (pip downloads there): $(du -sh /tmp 2>/dev/null | cut -f1)"
  fi

  sec "7. Setup state saved by the dashboard"
  PY="python3"; [ -x "$P/venv/bin/python" ] && PY="$P/venv/bin/python"
  if [ -d "$P/data" ]; then
    for f in "$P"/data/*.ready "$P"/data/*.stopped "$P"/data/*.pgid; do
      [ -e "$f" ] && line "  file: ${f#$P/}"
    done
    for f in "$P"/data/*_setup.json; do
      [ -f "$f" ] || continue
      line "  -- ${f#$P/}"
      "$PY" - "$f" <<'PYEOF' 2>&1 | cut -c1-230
import json, sys
try:
    d = json.load(open(sys.argv[1]))
except Exception as e:
    print("  unreadable:", e)
    sys.exit()
for k in ("status", "progress", "message", "error"):
    if d.get(k) not in (None, ""):
        print(f"  {k}: {d[k]}")
for l in (d.get("log") or [])[-12:]:
    print("   |", l)
PYEOF
    done
  fi

  sec "8. Last lines of the logs"
  if [ -n "$P" ]; then
    for f in "$P"/logs/server.log "$P"/logs/boss-ai.log "$P"/logs/comfyui.log "$P"/logs/comfyui_gpu*.log \
             "$P"/logs/ollama.log "$P"/logs/ollama-install.log "$P"/logs/watchdog.log \
             "$(ls -t "$P"/logs/install-*.log 2>/dev/null | head -1)"; do
      [ -s "$f" ] || continue
      line "  -- ${f#$P/}  (changed $(stat -c %y "$f" 2>/dev/null | cut -c1-16))"
      tail -n 14 "$f" 2>/dev/null | tr '\r' '\n' | tail -n 12 | cut -c1-220 | sed 's/^/     /'
    done
  fi

  sec "9. Ollama (chat models)"
  v="$(curl -s -m 5 http://127.0.0.1:11434/api/version 2>/dev/null)"
  line "  api: ${v:-NOT ANSWERING on 127.0.0.1:11434}"
  if have ollama; then
    line "  installed models:"; t 15 ollama list | head -15 | cut -c1-150 | sed 's/^/     /'
    line "  loaded in memory now:"; t 15 ollama ps | head -8 | cut -c1-150 | sed 's/^/     /'
  else
    line "  ollama is not installed"
  fi
  have nvidia-smi && t 15 nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv | sed 's/^/  /'

  sec "10. BOSS AI server"
  port="$(grep -E '^BOSS_SERVER_PORT=' "$P/.env" 2>/dev/null | tail -1 | cut -d= -f2-)"; port="${port:-8713}"
  h="$(curl -s -m 8 "http://127.0.0.1:${port}/health" 2>/dev/null)"
  if [ -n "$h" ]; then line "  /health: $(printf '%s' "$h" | head -c 900)"; else line "  /health: NOT ANSWERING on port ${port}"; fi
  MULTI="$(grep -h 'GPUs: one video job per card' "$P"/logs/*.log 2>/dev/null | tail -1 | cut -c1-200)"
  line "  multi-GPU mode in the logs: ${MULTI:-NOT announced (one card only, or old code)}"

  sec "11. Video engine"
  if [ -x "$P/comfyui/venv/bin/python" ]; then
    line "  python: $(t 90 "$P/comfyui/venv/bin/python" -c 'import torch; print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "gpus", torch.cuda.device_count())' | tail -1)"
  else
    line "  the video engine's Python is not created yet (setup has not reached PyTorch)"
  fi
  [ -f "$P/comfyui/ComfyUI/main.py" ] && line "  ComfyUI: downloaded" || line "  ComfyUI: NOT downloaded yet"
  for k in "${P}"/comfyui/ComfyUI/models/diffusion_models/*.safetensors; do
    [ -e "$k" ] && line "  model: $(basename "$k")  $(du -h "$k" 2>/dev/null | cut -f1)"
  done
  # one engine per card: how many run now, and how many there should be
  EXP="${NGPU:-0}"
  CAPE="$(grep -E '^BOSS_VIDEO_CARDS=' "$P/.env" 2>/dev/null | tail -1 | cut -d= -f2- | tr -d "\"' \r")"
  if [ -n "$CAPE" ] && [ "$CAPE" -gt 0 ] 2>/dev/null && [ "$CAPE" -lt "${EXP:-0}" ]; then EXP="$CAPE"; fi
  ENG="$(ps -eo args= 2>/dev/null | grep -c '[c]omfyui/ComfyUI/main.py')"
  line "  video engines running: ${ENG} of ${EXP} (one per card)"

  sec "12. LTX-2.5 access (Hugging Face token and licence)"
  T="$(grep -E '^HF_TOKEN=' "$P/.env" 2>/dev/null | tail -1 | cut -d= -f2- | tr -d "\"' \r")"
  if [ -z "$T" ]; then
    line "  no HF_TOKEN in .env  -> LTX-2.5 cannot download"
  else
    # the token goes to curl on its standard input, so it is not in the process list
    c="$(printf 'header = "Authorization: Bearer %s"\n' "$T" | curl -s -o /dev/null -m 20 -K - -w '%{http_code}' https://huggingface.co/api/whoami-v2 2>/dev/null)"
    WHOC="$c"
    line "  Hugging Face accepts the saved key: HTTP ${c:-none}   (200 = valid, 401 = wrong or expired)"
    c="$(printf 'header = "Authorization: Bearer %s"\n' "$T" | curl -s -o /dev/null -I -L -m 25 -K - -w '%{http_code}' https://huggingface.co/Lightricks/LTX-2.5/resolve/main/vae/ltx-2.5-audio-vae-bf16.safetensors 2>/dev/null)"
    LTXC="$c"
    line "  LTX-2.5 download test: HTTP ${c:-none}   (200 = ok, 403 = licence not accepted yet, 401 = key problem)"
  fi
  T=""

  sec "Quick reading"
  [ "$OLD" -gt 0 ] && line "  * ${OLD} fix(es) are missing on this server. Update the code first (unzip BossAiV2.zip over the project, then: bash restart.sh)."
  if [ "${RUNNING:-0}" -gt 0 ] && [ -n "$RXMBS" ]; then
    awk -v r="$RXMBS" 'BEGIN{ if (r + 0 < 0.3) print "  * a setup is running but almost nothing arrives (" r " MB/s): the connection is slow, or the install is stuck."}'
  fi
  [ -n "$P" ] && ! grep -qE '^HF_TOKEN=.+' "$P/.env" 2>/dev/null && line "  * no Hugging Face token is set, so LTX-2.5 cannot be downloaded."
  [ -z "$h" ] && line "  * the BOSS AI server does not answer: check logs/server.log above, then: bash restart.sh"
  [ "${WHOC:-}" = 401 ] && line "  * Hugging Face does not accept the saved key (401): make a new Read key at https://huggingface.co/settings/tokens and save it with: bash set_token.sh"
  [ "${LTXC:-}" = 403 ] && line "  * Hugging Face refuses the LTX-2.5 file (403): open https://huggingface.co/Lightricks/LTX-2.5 logged in to the SAME account the key belongs to and press 'Agree and access'. A fine-grained key must also allow reading gated repos (or make a classic Read key)."
  if [ -f "$P/data/video.ready" ] && [ "${EXP:-0}" -gt 0 ] && [ "${ENG:-0}" -lt "${EXP:-0}" ] 2>/dev/null; then
    line "  * only ${ENG} of ${EXP} video engines are running. Start the missing ones with: bash video.sh start   (the watchdog also tries every 10 minutes)"
  fi
  if [ "${NGPU:-0}" -gt 1 ] 2>/dev/null; then
    CAPV="$(grep -E '^BOSS_VIDEO_CARDS=' "$P/.env" 2>/dev/null | tail -1 | cut -d= -f2- | tr -d "\"' \r")"
    if [ -n "$CAPV" ] && [ "$CAPV" -lt "$NGPU" ] 2>/dev/null; then
      line "  * the machine has ${NGPU} GPUs but BOSS_VIDEO_CARDS=${CAPV} limits BOSS AI to ${CAPV} of them (the dashboard shows only those). Delete that line from .env and run: bash restart.sh"
    elif [ -z "$MULTI" ]; then
      line "  * the machine has ${NGPU} GPUs but BOSS AI did not start in multi-GPU mode (so the panel shows one card). Update the code (bash fix.sh) and restart."
    fi
  fi
  line "  (end of report)"
}

OUT_DIR="${P:-.}/logs"
mkdir -p "$OUT_DIR" 2>/dev/null
OUT="${OUT_DIR}/diagnose-$(date +%Y%m%d-%H%M%S).txt"
report 2>&1 | redact | tee "$OUT"
printf '\nSaved: %s\nCopy everything from the first line to "(end of report)" and paste it in the chat.\n' "$OUT"
