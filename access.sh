#!/usr/bin/env bash
#  BOSS AI MODEL V8 — access.sh       Build By Ali Raja
#  Shows how to get into the dashboard: address, username, password, API key.
#  Usage: bash access.sh
. "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
load_env
brand
URL=""; [ -f "${HERE}/data/tunnel.url" ] && URL="$(cat "${HERE}/data/tunnel.url")"
if pid_alive "${HERE}/data/cloudflared.pid" "cloudflared" >/dev/null; then :; else URL=""; fi

printf '  %sDashboard (from anywhere):%s  ' "${C_B}" "${C_0}"
if [ -n "$URL" ]; then printf '%s/dashboard\n' "$URL"
elif [ -n "${CF_TUNNEL_HOSTNAME:-}" ]; then printf 'https://%s/dashboard  %s(tunnel not running — run: bash tunnel.sh)%s\n' "${CF_TUNNEL_HOSTNAME}" "${C_Y}" "${C_0}"
elif [ -n "${CF_TUNNEL_TOKEN:-}" ]; then printf 'your Cloudflare hostname (named tunnel)\n'
else printf '%s(tunnel not running — run: bash tunnel.sh)%s\n' "${C_Y}" "${C_0}"; fi
if [ -z "${CF_TUNNEL_TOKEN:-}" ]; then
  printf '  %sThis free address changes on every restart. For a fixed one:%s\n' "${C_D}" "${C_0}"
  printf '  %s  bash tunnel.sh set-token <TOKEN> <your.hostname.com>%s\n' "${C_D}" "${C_0}"
fi
printf '  %sOn this server:%s             %s/dashboard\n' "${C_B}" "${C_0}" "$(api_base)"
printf '\n'
printf '  %sUsername:%s  %s\n' "${C_B}" "${C_0}" "${BOSS_ADMIN_USER:-admin}"
if [ -n "${BOSS_ADMIN_PASSWORD:-}" ]; then
  printf '  %sPassword:%s  %s\n' "${C_B}" "${C_0}" "${BOSS_ADMIN_PASSWORD}"
else
  printf '  %sPassword:%s  (not set — the dashboard asks for the API key instead)\n' "${C_B}" "${C_0}"
fi
printf '  %sAPI key:%s   %s   %s(for scripts: header X-API-Key)%s\n' "${C_B}" "${C_0}" "$(api_key)" "${C_D}" "${C_0}"
printf '\n  %sChange the password:%s  bash access.sh --new-password\n\n' "${C_D}" "${C_0}"

if [ "${1:-}" = "--new-password" ]; then
  [ -f "${HERE}/.env" ] || die ".env not found"
  NEW="$("$VPY" -c "import secrets;a='abcdefghjkmnpqrstuvwxyzABCDEFGHJKMNPQRSTUVWXYZ23456789';print(''.join(secrets.choice(a) for _ in range(20)))")"
  if grep -q '^BOSS_ADMIN_PASSWORD=' "${HERE}/.env"; then
    sed -i "s|^BOSS_ADMIN_PASSWORD=.*|BOSS_ADMIN_PASSWORD=${NEW}|" "${HERE}/.env"
  else
    printf 'BOSS_ADMIN_PASSWORD=%s\n' "$NEW" >> "${HERE}/.env"
  fi
  ok "new password: ${NEW}"
  info "restarting the engine so it takes effect (everyone is signed out)…"
  bash "${HERE}/restart.sh" >/dev/null 2>&1 && ok "done" || warn "restart failed — run: bash restart.sh"
fi
