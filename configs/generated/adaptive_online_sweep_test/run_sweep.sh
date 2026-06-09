#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."

python infer_batch.py --config DL-Final-Project/configs/generated/adaptive_online_sweep_test/adaptive_error_only_mingap2_maxgap5_eq08_fq09.yaml
python infer_batch.py --config DL-Final-Project/configs/generated/adaptive_online_sweep_test/adaptive_error_only_mingap2_maxgap7_eq08_fq09.yaml
python infer_batch.py --config DL-Final-Project/configs/generated/adaptive_online_sweep_test/adaptive_error_or_flow_guarded_mingap2_maxgap5_eq08_fq09.yaml
python infer_batch.py --config DL-Final-Project/configs/generated/adaptive_online_sweep_test/adaptive_error_or_flow_guarded_mingap2_maxgap7_eq08_fq09.yaml
