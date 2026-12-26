#!/bin/bash
# fetch.sh SESSION REMOTE LOCAL [REMOTE LOCAL ...]: sequential downloads from one Colab session
s=$1; shift
while [ $# -gt 1 ]; do CS=$s "$PY" remote/colab.py get "$1" "$2" 2>&1 | tail -1; shift 2; done
