#!/usr/bin/env bash
#  BOSS AI MODEL V8 — dataset_build.sh   Build By Ali Raja
#  Builds the Track B training set from the interaction log.
#  Usage: bash dataset_build.sh [--write] [--out DIR]
. "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

WRITE=0; OUT="${HERE}/data/dataset"
while [ $# -gt 0 ]; do
  case "$1" in
    --write) WRITE=1 ;;
    --out) shift; OUT="${1:?}" ;;
    -h|--help) sed -n '2,6p' "$0" | sed 's/^#//; s/^ //'; exit 0 ;;
    *) die "unknown option: $1" ;;
  esac; shift
done

brand
need_venv
load_env

cd "$HERE"
if [ "$WRITE" -eq 1 ]; then
  info "building and WRITING the dataset to ${OUT}"
  "$VPY" - "$OUT" <<'PYEOF'
import sys, json
sys.path.insert(0, ".")
from pathlib import Path
from app.config import get_settings
from app.training.dataset import DatasetBuilder
s = get_settings()
b = DatasetBuilder(s.data_dir)
report, train, test = b.build(out_dir=Path(sys.argv[1]))
print(json.dumps(report.to_dict(), indent=2))
PYEOF
else
  info "previewing (nothing written — pass --write to produce the files)"
  "$VPY" - <<'PYEOF'
import sys, json
sys.path.insert(0, ".")
from app.config import get_settings
from app.training.dataset import DatasetBuilder
s = get_settings()
report, train, test = DatasetBuilder(s.data_dir).build()
print(json.dumps(report.to_dict(), indent=2))
PYEOF
fi
RC=$?
printf '\n'
[ $RC -eq 0 ] && ok "done" || bad "failed (exit ${RC})"
printf '  %sNothing was trained. See TRAINING.md.%s\n\n' "${C_D}" "${C_0}"
exit $RC
