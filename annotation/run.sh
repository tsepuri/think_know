#!/bin/sh
# Restarts the server if it crashes.
#   start: tmux new -d -s think_know_annotation "sg ssl-cert ./run.sh"
#   stop:  kill $(cat run.pid)   (stops this loop and the server it's running)
cd "$(dirname "$0")"
set -a; . ./.env; set +a
echo $$ > run.pid
trap 'kill $child 2>/dev/null; rm -f run.pid; exit 0' TERM INT
while true; do
  node server.js >> server.log 2>&1 &
  child=$!
  wait $child
  sleep 2
done
