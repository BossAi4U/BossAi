#!/usr/bin/env bash
#  BOSS AI MODEL V8 — logs.sh         Build By Ali Raja
#  Usage: bash logs.sh [-f] [-n LINES] [--server] [--errors] [--request-id ID]
. "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

FOLLOW=0; LINES=80; WHICH="app"; FILTER=""
while [ $# -gt 0 ]; do
  case "$1" in
    -f|--follow) FOLLOW=1 ;;
    -n) shift; LINES="${1:-80}" ;;
    --server) WHICH="server" ;;
    --errors) FILTER='"level": *"(ERROR|CRITICAL)"|ERROR|Traceback' ;;
    --request-id) shift; FILTER="$1" ;;
    -h|--help) sed -n '2,5p' "$0" | sed 's/^#//'; exit 0 ;;
    *) echo "unknown option: $1"; exit 1 ;;
  esac
  shift
done

FILE="$APP_LOG"; [ "$WHICH" = "server" ] && FILE="$RUN_LOG"
[ -f "$FILE" ] || die "no log file at ${FILE} yet (has it ever started?)"

if [ -n "$FILTER" ]; then
  if [ "$FOLLOW" -eq 1 ]; then tail -n "$LINES" -f "$FILE" | grep -E --line-buffered "$FILTER"
  else tail -n 4000 "$FILE" | grep -E "$FILTER" | tail -n "$LINES"; fi
else
  if [ "$FOLLOW" -eq 1 ]; then tail -n "$LINES" -f "$FILE"; else tail -n "$LINES" "$FILE"; fi
fi
