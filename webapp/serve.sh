#!/usr/bin/env bash
#
# Start the PlantSeg inspection app, optionally behind a Cloudflare tunnel.
#
#   ./serve.sh                 local only  -> http://127.0.0.1:5000
#   ./serve.sh tunnel          + a public Cloudflare quick-tunnel URL
#   ./serve.sh tunnel-email    + the same, gated by an email one-time PIN
#
# Secrets live in webapp/.env (gitignored, mode 600). Real environment
# variables win over that file, so you can always do:
#
#   INSPECT_PASSWORD='...' ./serve.sh
#
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT"

ENV_FILE="$HERE/.env"
MODE="${1:-local}"
EMAIL="${ALLOWED_EMAIL:-}"

# --------------------------------------------------------------------------- #
# secrets
# --------------------------------------------------------------------------- #
if [[ ! -f "$ENV_FILE" ]]; then
  {
    echo "# Secrets for the PlantSeg inspection app. Never commit this file."
    echo "INSPECT_PASSWORD=change-me"
    echo "INSPECT_SECRET=$(openssl rand -hex 32)"
  } > "$ENV_FILE"
  chmod 600 "$ENV_FILE"
  echo "Created $ENV_FILE with a fresh session secret." >&2
  echo "Set INSPECT_PASSWORD in it, then run this script again." >&2
  exit 1
fi

# Read the file ourselves so that real environment variables win over it.
PW_SOURCE="webapp/.env"
if [[ -n "${INSPECT_PASSWORD:-}" ]]; then
  PW_SOURCE="the environment"
fi

while IFS= read -r line || [[ -n "$line" ]]; do
  line="${line%$'\r'}"
  [[ "$line" =~ ^[[:space:]]*$ ]] && continue
  [[ "$line" =~ ^[[:space:]]*# ]] && continue
  [[ "$line" != *=* ]] && continue
  key="${line%%=*}"
  val="${line#*=}"
  key="${key//[[:space:]]/}"
  val="${val#"${val%%[![:space:]]*}"}"
  val="${val%"${val##*[![:space:]]}"}"
  val="${val%\"}"; val="${val#\"}"
  val="${val%\'}"; val="${val#\'}"
  [[ -n "${!key:-}" ]] && continue          # already set in the environment
  export "$key=$val"
done < "$ENV_FILE"
if [[ -z "${INSPECT_PASSWORD:-}" || "$INSPECT_PASSWORD" == "change-me" ]]; then
  echo "INSPECT_PASSWORD is unset or still 'change-me' in $ENV_FILE." >&2
  echo "Pick a passphrase, put it in that file, and re-run." >&2
  exit 1
fi

PORT="${PORT:-5000}"
echo "password source: $PW_SOURCE"
echo

# --------------------------------------------------------------------------- #
# usage -- checked before anything starts, so a typo costs nothing
# --------------------------------------------------------------------------- #
case "$MODE" in
  local|tunnel|tunnel-email) ;;
  *)
    echo "usage: $0 [local|tunnel|tunnel-email]" >&2
    echo "  local         this machine only" >&2
    echo "  tunnel        + a public URL, no email gate" >&2
    echo "  tunnel-email  + a public URL, gated by an email one-time PIN" >&2
    exit 2
    ;;
esac
if [[ "$MODE" == "tunnel-email" && -z "$EMAIL" ]]; then
  echo "tunnel-email needs an address, e.g." >&2
  echo "    ALLOWED_EMAIL='supervisor@ljmu.ac.uk' ./webapp/serve.sh tunnel-email" >&2
  echo "(use plain 'tunnel' if you don't want the email gate)" >&2
  exit 1
fi
if [[ "$MODE" != "local" ]] && ! command -v cloudflared >/dev/null 2>&1; then
  echo "cloudflared is not installed. Install it with:  brew install cloudflared" >&2
  exit 1
fi

# --------------------------------------------------------------------------- #
# pre-flight: the port must be free. Otherwise our app fails to bind, while the
# health check below happily passes against whatever is *already* listening --
# which is how you end up with a tunnel pointing at a stale process.
# --------------------------------------------------------------------------- #
if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "port $PORT is already in use:" >&2
  lsof -nP -iTCP:"$PORT" -sTCP:LISTEN | sed 's/^/    /' >&2
  echo >&2
  echo "Stop that process, or use a different port, e.g." >&2
  echo "    PORT=5057 ./webapp/serve.sh tunnel-email" >&2
  echo >&2
  echo "(on macOS, port 5000 is also used by AirPlay Receiver -- turn it off in" >&2
  echo " System Settings > General > AirDrop & Handoff, or just pick another port)" >&2
  exit 1
fi

# --------------------------------------------------------------------------- #
# the app
# --------------------------------------------------------------------------- #
echo "starting the app on http://127.0.0.1:$PORT ..."
uv run --with flask --with pillow python webapp/app.py &
APP_PID=$!

cleanup() {
  echo
  echo "stopping (app pid $APP_PID) ..."
  kill "$APP_PID" 2>/dev/null || true
  wait "$APP_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

for _ in $(seq 1 60); do
  if curl -fsS -o /dev/null "http://127.0.0.1:$PORT/login" 2>/dev/null; then
    ready=1
    break
  fi
  if ! kill -0 "$APP_PID" 2>/dev/null; then
    echo "the app exited before it became reachable; see the output above." >&2
    exit 1
  fi
  sleep 0.5
done
if [[ -z "${ready:-}" ]]; then
  echo "the app did not answer on port $PORT within 30s." >&2
  exit 1
fi
echo "app is up."
echo

# --------------------------------------------------------------------------- #
# transport
# --------------------------------------------------------------------------- #
case "$MODE" in
  local)
    echo "Local only. Open http://127.0.0.1:$PORT and sign in with INSPECT_PASSWORD."
    echo "Press Ctrl-C to stop."
    wait "$APP_PID"
    ;;

  tunnel|tunnel-email)
    echo "opening a Cloudflare quick tunnel ..."
    if [[ "$MODE" == "tunnel-email" ]]; then
      echo "(email-gated; the https://....trycloudflare.com URL appears below)"
      echo
      exec cloudflared tunnel --url "http://127.0.0.1:$PORT" --allowed-mail "$EMAIL"
    else
      echo "(no email gate -- anyone with the URL reaches the app login screen)"
      echo "(the https://....trycloudflare.com URL appears below)"
      echo
      exec cloudflared tunnel --url "http://127.0.0.1:$PORT"
    fi
    ;;

  *)
    echo "usage: $0 [local|tunnel|tunnel-email]" >&2
    exit 2
    ;;
esac
