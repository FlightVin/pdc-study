# Extract the A6 control reporting-seed results (seeds 100-109) from the raw npz on $S2 (read-only).
# Run inside a CPU allocation: ssh babel "srun --jobid=<id> --overlap -n1 -c1 bash -s" < a6_extract.sh
PY=/data/user_data/$USER/pdc-study/venv2/bin/python
cd /data/user_data/$USER/pdc-study/study2/p1d/raw/a6 && ls -la */*/agg_report*.npz | awk '{print $5, $9}' | head -3
$PY -I - <<'PYEOF'
import glob, json, numpy as np, os
out = {}
for p in sorted(glob.glob("*/*/agg_report_tabular_*.npz")):
    z = np.load(p, allow_pickle=False)
    keys = list(z.keys())
    a = z["agg_state_mean"]          # (metric, stat, head, ckpt)
    out[p] = dict(abs_mean_err=a[2, :, 0, -1].tolist(), w1=a[0, :, 0, -1].tolist(), shape=list(a.shape))
print(json.dumps(dict(keys=keys, cells=out)))
PYEOF
