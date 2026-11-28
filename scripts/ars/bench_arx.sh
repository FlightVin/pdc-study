#!/usr/bin/env bash
# BENCHMARK (not production; study "arx" preflight Pass 4). Runs each production job type (3 packed runs, fused path,
# production configuration, fresh start) for 120K agent steps in a scratch root and reports steady-state agent steps
# per second per run between 60K and 120K steps (after warm-up and compilation), from episodes.jsonl timestamps.
# Usage (on a GPU node, repo root): bash scripts/ars/bench_arx.sh <scratch_root>
set -u
source scripts/ars/env.sh
ROOT=$1
mkdir -p "$ROOT"
declare -A PACKS=(
  [gen]="Breakout:c51:plain:1,Breakout:hlgauss:plain:1,Pong:c51:plain:1"
  [preplain]="Pong:hlgauss:plain:1,Pong:pdc:plain:1,Breakout:pdc:plain:1"
  [ln]="Pong:c51:layernorm:1,Pong:hlgauss:layernorm:1,Pong:pdc:layernorm:1"
)
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for k in gen preplain ln; do
  d="$ROOT/bench-$k"
  rm -rf -- "$d"
  python scripts/ars/run_pack.py --run-root "$d" --label "bench-$k" --runs "${PACKS[$k]}" --impl fused \
      --git-commit "$ARS_GIT_COMMIT" --test-env-steps 120000 > "$ROOT/bench-$k.out" 2>&1
  echo "pack $k exit $?"
  python - "$d" "$k" <<'EOF'
import glob, json, os, sys
d, k = sys.argv[1], sys.argv[2]
for rd in sorted(glob.glob(os.path.join(d, "ars-*"))):
    ep = [json.loads(l) for l in open(os.path.join(rd, "metrics", "episodes.jsonl"))]
    a = [e for e in ep if e["env_steps"] >= 60_000]
    if len(a) < 2:
        print(k, os.path.basename(rd), "too few episodes"); continue
    sps = (a[-1]["env_steps"] - a[0]["env_steps"]) / (a[-1]["time"] - a[0]["time"])
    sysf = sorted(glob.glob(os.path.join(d, "system", "*.jsonl")))
    mem = max((int(g["mem_used_mb"]) for l in open(sysf[0]) for g in json.loads(l).get("gpu", [])
               if isinstance(g, dict) and "mem_used_mb" in g), default=None) if sysf else None
    print(json.dumps({"pack": k, "run": os.path.basename(rd), "steps_per_s_60k_120k": round(sps, 1),
                      "window_steps": a[-1]["env_steps"] - a[0]["env_steps"], "gpu_mem_used_max_mb": mem}))
EOF
done
