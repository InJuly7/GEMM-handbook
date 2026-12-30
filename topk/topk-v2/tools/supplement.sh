#!/bin/bash
set -eo pipefail
# Only the high-overflow C workload is the selection gate.
check() {
  MODES=$1 ROUNDS=9 bash tools/test.sh time "$2" "${@:3}"
  MODES=$1 bash tools/test.sh pmc "$2" "${@:3}"
}
check 'H Z L' stress restore/r{00,16,17,18,22}.cu mainline/p{00,04,05,07}.cu
check 'F S M' emit restore/r{00,18,19,20,21,22}.cu mainline/p07.cu
check 'R T P' path restore/r{00,22}.cu controls/x_{reg2,reg4,noexit}.cu
