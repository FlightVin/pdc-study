import json, os
A = "/data/user_data/vineethb/pdc-study/arx/runs"
for g in ("breakout", "qbert", "seaquest", "asterix"):
    for m in ("c51", "pdc"):
        row = []
        for b in ("", "-ut"):
            for s in (1, 2):
                r = f"ars-{m}{b}-{g}-s{s}"
                last = None
                with open(f"{A}/{r}/metrics/train_diag.jsonl", "rb") as f:
                    f.seek(0, 2); n = f.tell(); f.seek(max(0, n - 200000))
                    for l in f.read().decode(errors="ignore").splitlines()[1:]:
                        try: last = json.loads(l)
                        except Exception: pass
                row.append(f"{'ut' if b else 'mean'}s{s}={last.get('denominator'):.0f}")
        print(g, m, row)
