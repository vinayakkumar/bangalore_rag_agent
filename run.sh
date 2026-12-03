#!/usr/bin/env bash
# Start the chatbot and restart it automatically if the process crashes
# (for example a native segfault). Ctrl+C or a normal exit stops it for good.
#
#   ./run.sh
cd "$(dirname "$0")" || exit 1

while true; do
  .venv/bin/python app.py
  code=$?
  if [ "$code" -eq 0 ] || [ "$code" -eq 130 ] || [ "$code" -eq 143 ]; then
    exit "$code"   # clean exit, Ctrl+C or SIGTERM: do not restart
  fi
  echo "app.py exited with code $code, restarting in 2 seconds (reload the browser tab)..." >&2
  sleep 2
done
