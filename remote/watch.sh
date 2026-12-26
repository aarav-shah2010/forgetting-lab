#!/bin/bash
# watch.sh SESSION PATTERN [MAXMIN]: return when PATTERN appears in any lab*/results/*.log of my own Colab session
for i in $(seq 1 $(( ${3:-60} * 60 / 45 ))); do
  o=$(CS=$1 "$PY" remote/colab.py run "grep -ahE '$2' /content/lab*/results/*.log | tail -n 3; tail -qn 1 /content/lab*/results/*.log" 2>&1); echo "$o" | grep -qE "$2" && { echo "$o"; exit 0; }; sleep 45
done; echo "timeout"; echo "$o"
