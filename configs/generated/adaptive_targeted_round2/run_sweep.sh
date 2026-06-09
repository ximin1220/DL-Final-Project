#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."

python infer_batch.py --config configs/generated/adaptive_targeted_round2/r2_error_only_mingap2_maxgap7_eq080.yaml
python infer_batch.py --config configs/generated/adaptive_targeted_round2/r2_error_only_mingap2_maxgap7_eq085.yaml
python infer_batch.py --config configs/generated/adaptive_targeted_round2/r2_error_only_mingap2_maxgap7_eq090.yaml
python infer_batch.py --config configs/generated/adaptive_targeted_round2/r2_error_only_mingap3_maxgap7_eq085.yaml
python infer_batch.py --config configs/generated/adaptive_targeted_round2/r2_guarded_mingap3_maxgap5_eq090_fq090.yaml
python infer_batch.py --config configs/generated/adaptive_targeted_round2/r2_guarded_mingap3_maxgap5_eq092_fq090.yaml
python infer_batch.py --config configs/generated/adaptive_targeted_round2/r2_guarded_mingap3_maxgap5_eq090_fq095.yaml
python infer_batch.py --config configs/generated/adaptive_targeted_round2/r2_guarded_mingap3_maxgap5_eq092_fq095.yaml
python infer_batch.py --config configs/generated/adaptive_targeted_round2/r2_efficiency_mingap2_maxgap7_eq075_fq075.yaml
python infer_batch.py --config configs/generated/adaptive_targeted_round2/r2_efficiency_mingap2_maxgap7_eq080_fq075.yaml
