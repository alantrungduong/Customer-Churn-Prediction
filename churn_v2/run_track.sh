#!/usr/bin/env bash
# Run the modelling + post-model + governance chain for one track.
# Usage: bash churn_v2/run_track.sh <simulated|kaggle> [python]
set -u
T=$1; PY=${2:-.venv/Scripts/python.exe}; L=churn_v2/artifacts/logs; mkdir -p $L
for s in hpo select calibrate threshold final; do
  $PY -W ignore -m churn_v2.pipelines.experiments --track $T --stage $s > $L/${T}_$s.log 2>&1 || { echo "FAILED $T $s"; tail -6 $L/${T}_$s.log; exit 1; }
  grep "done in" $L/${T}_$s.log
done
$PY -W ignore -m churn_v2.pipelines.post_model --track $T --stage all > $L/${T}_post.log 2>&1 || { echo "FAILED post $T"; tail -8 $L/${T}_post.log; }
grep "done in" $L/${T}_post.log
$PY -W ignore -m churn_v2.governance.mlflow_adapter --track $T > $L/${T}_gov.log 2>&1 || { echo "FAILED gov $T"; tail -8 $L/${T}_gov.log; }
tail -3 $L/${T}_gov.log
