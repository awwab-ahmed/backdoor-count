#!/bin/bash
# end to end check on a tiny subset, writes to results_smoke/ and figures_smoke/
set -e
cd "$(dirname "$0")/.."
rm -rf results_smoke figures_smoke
python -m bdc.run --config configs/smoke.yaml --out_dir results_smoke
python -m bdc.analyze --results results_smoke --out figures_smoke
