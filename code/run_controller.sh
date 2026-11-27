#!/usr/bin/env bash
source ~/phd-venv/bin/activate
export MQTT_USER='kria_services'
export MQTT_PASS='<REDACTED - set your own>'
cd /home/ubuntu/kria_services
MODE="${1:-fuzzy}"
if [ "$MODE" = "fuzzy" ]; then
  exec python3 fuzzy_controller_v2.py --mode fuzzy
else
  exec python3 fuzzy_controller_v2.py --mode "$MODE" --fan-rest "${2:-3}" --pump-rest "${3:-10}"
fi
