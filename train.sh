#!/usr/bin/env bash
#  BOSS AI MODEL V8 — train.sh         Build By Ali Raja
#
#  Fine-tunes ONE model on the collective's best answers (Track B).
#
#  This takes the GPU EXCLUSIVELY for hours. It refuses to start while the
#  service is running, and it refuses to promote the result without an eval.
#
#  Usage: bash train.sh --base MODEL [--epochs N] [--yes]
#         bash train.sh --check          # prerequisites only, trains nothing
. "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

BASE=""; EPOCHS=2; YES=0; CHECK=0
while [ $# -gt 0 ]; do
  case "$1" in
    --base) shift; BASE="${1:?}" ;;
    --epochs) shift; EPOCHS="${1:?}" ;;
    --yes|-y) YES=1 ;;
    --check) CHECK=1 ;;
    -h|--help) sed -n '2,12p' "$0" | sed 's/^#//; s/^ //'; exit 0 ;;
    *) die "unknown option: $1" ;;
  esac; shift
done

brand
need_venv
load_env
FAILED=0

head1 "1. THE SERVICE MUST BE STOPPED"
if pid="$(running_pid)"; then
  bad "the engine is running (pid ${pid})"
  info "training needs the whole card. Stop it first: bash stop.sh"
  FAILED=1
else
  ok "not running"
fi

head1 "2. GPU"
if command -v nvidia-smi >/dev/null 2>&1; then
  LINE="$(nvidia-smi --query-gpu=name,memory.total,memory.free,compute_cap --format=csv,noheader 2>/dev/null | head -1)"
  if [ -n "$LINE" ]; then
    ok "$LINE"
    FREE="$(printf '%s' "$LINE" | awk -F', ' '{print $3}' | tr -d ' MiB')"
    [ -n "$FREE" ] && [ "$FREE" -lt 20000 ] 2>/dev/null && { bad "only ${FREE} MiB free — a QLoRA on an 8B model needs roughly 20 GB"; FAILED=1; }
    OTHERS="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | grep -c . || echo 0)"
    [ "$OTHERS" != "0" ] && { bad "${OTHERS} other process(es) are using the GPU — including possibly your video system"; FAILED=1; }
  else
    bad "nvidia-smi returned nothing"; FAILED=1
  fi
else
  bad "no nvidia-smi — training needs a GPU"; FAILED=1
fi

head1 "3. PYTORCH / sm_120"
TORCH="$("$VPY" -c 'import torch;a=torch.cuda.get_arch_list();print(torch.__version__, torch.version.cuda, "sm_120" if "sm_120" in a else "NO_sm_120")' 2>&1 || echo "NOT_INSTALLED")"
case "$TORCH" in
  *NOT_INSTALLED*|*ModuleNotFound*)
    bad "PyTorch is not installed in the venv"
    info "for a 50-series card: ./venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu128"
    FAILED=1 ;;
  *NO_sm_120*)
    bad "PyTorch does not support sm_120: ${TORCH}"
    info "Blackwell needs a cu128 build. Reinstall with the cu128 index URL above."
    FAILED=1 ;;
  *) ok "torch ${TORCH}" ;;
esac

head1 "4. TRAINING LIBRARIES"
for mod in peft trl transformers datasets bitsandbytes accelerate; do
  if "$VPY" -c "import ${mod}" 2>/dev/null; then ok "${mod}"
  else bad "${mod} is missing"; MISSING=1; fi
done
if [ "${MISSING:-0}" = "1" ]; then
  info "install them yourself (they are NOT in requirements.txt — they pull a lot):"
  info "  ./venv/bin/pip install 'transformers>=4.44' peft trl datasets accelerate bitsandbytes"
  FAILED=1
fi

head1 "5. DATASET"
DS="$(cd "$HERE" && "$VPY" - <<'PYEOF' 2>&1
import sys, json
sys.path.insert(0, ".")
from app.config import get_settings
from app.training.dataset import DatasetBuilder
s = get_settings()
r, train, test = DatasetBuilder(s.data_dir).build()
print(json.dumps({"train": r.train, "test": r.test, "ready": r.ready, "verdict": r.verdict}))
PYEOF
)"
TRAIN_N="$(printf '%s' "$DS" | "$VPY" "${HERE}/tools/jq.py" "$(cat <<<"$DS")" 'd["train"]' 2>/dev/null)"
READY="$(printf '%s' "$DS" | "$VPY" "${HERE}/tools/jq.py" "$DS" 'd["ready"]' 2>/dev/null)"
VERDICT="$("$VPY" "${HERE}/tools/jq.py" "$DS" 'd["verdict"]' 2>/dev/null)"
info "${VERDICT:-could not read the dataset report}"
if [ "$READY" != "True" ]; then
  bad "the dataset is not ready"
  FAILED=1
else
  ok "${TRAIN_N} training sample(s)"
fi

head1 "6. BASE MODEL"
if [ -z "$BASE" ]; then
  bad "--base is required, e.g. --base Qwen/Qwen3-8B"
  info "pick a mid-size instruct model: a QLoRA on 8B-14B fits 32 GB; a full"
  info "fine-tune does not, and neither does a 70B QLoRA with real context."
  FAILED=1
else
  ok "base: ${BASE}"
fi

printf '\n'
if [ "$CHECK" -eq 1 ]; then
  if [ "$FAILED" -eq 1 ]; then
    printf '%s--check: NOT ready to train.%s Fix the ✘ items above.\n\n' "${C_Y}${C_B}" "${C_0}"
    exit 1
  fi
  printf '%s--check: ready to train.%s Nothing was trained.\n\n' "${C_G}${C_B}" "${C_0}"
  exit 0
fi

[ "$FAILED" -eq 1 ] && die "prerequisites not met — nothing was trained"

head1 "7. CONFIRM"
cat <<EOF
  This will:
    - take the GPU exclusively for HOURS
    - QLoRA fine-tune ${BASE} on ${TRAIN_N} samples, ${EPOCHS} epoch(s)
    - write the adapter to data/training_runs/
  It will NOT:
    - promote the result to production
    - touch your existing Ollama models
EOF
printf '\n'
if [ "$YES" -ne 1 ]; then
  [ -t 0 ] || die "not interactive; re-run with --yes if you are sure"
  printf '  %sType exactly "train" to proceed: %s' "${C_Y}" "${C_0}"
  read -r a
  [ "$a" = "train" ] || { info "cancelled — nothing was trained"; exit 0; }
fi

head1 "8. TRAINING"
RUN_DIR="${HERE}/data/training_runs/$(date -u '+%Y%m%d-%H%M%S')"
mkdir -p "$RUN_DIR"
bash "${HERE}/dataset_build.sh" --write --out "${RUN_DIR}/data" >/dev/null || die "dataset build failed"
ok "dataset written to ${RUN_DIR}/data"

info "starting QLoRA — this is the long part. Log: ${RUN_DIR}/train.log"
set +e
(cd "$HERE" && "$VPY" -m app.training.qlora \
  --base "$BASE" --data "${RUN_DIR}/data/train.jsonl" \
  --out "${RUN_DIR}/adapter" --epochs "$EPOCHS" 2>&1 | tee "${RUN_DIR}/train.log")
RC=$?
set -e
[ $RC -ne 0 ] && die "training failed (exit ${RC}); see ${RUN_DIR}/train.log"
ok "adapter written to ${RUN_DIR}/adapter"

printf '\n'
cat <<EOF
  ${C_B}What you must do before using it:${C_0}
    1. Merge and convert to GGUF, then: ollama create boss-ai:v1 -f Modelfile
    2. Evaluate it against the HELD-OUT split and the golden set:
         bash eval.sh --modes standard
       comparing boss-ai:v1 against your current model.
    3. Promote it ONLY if it wins. Keep the previous model either way.

  ${C_D}An untested fine-tune swapped in as the default is how a working system
  quietly gets worse. See TRAINING.md.${C_0}
EOF
printf '\n'
