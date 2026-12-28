#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
./cpu summary28.py
./cpu current.py
./cpu results.py
./cpu sensitivity.py
./cpu snapshot.py
./cpu status27.py
