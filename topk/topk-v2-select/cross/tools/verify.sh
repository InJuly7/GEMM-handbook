#!/bin/bash
# Offline checks from the cross/ directory. Optional --bin points at saved local binaries.
set -eo pipefail
python3 -B tools/report.py "$@"
python3 -B tools/critical.py
python3 -B tools/route.py
python3 -B tools/overview.py
python3 -B tools/followup.py
python3 -B tools/long_path.py
python3 -B tools/wave_count.py
python3 -B tools/paired_model.py
python3 -B tools/combination.py
python3 -B tools/grouped.py
python3 -B tools/fusion.py
python3 -B tools/wave.py
python3 -B tools/check_meta.py
python3 -B tools/coverage.py
python3 -B tools/audit.py "$@"
