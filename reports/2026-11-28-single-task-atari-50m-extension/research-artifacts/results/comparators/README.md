# Comparators for report §3.9 (owner instruction 2026-11-30)

| file | content |
|---|---|
| `published_extracted.json` | raw per-game scores from published sources, with URL (commit or arXiv version), table, protocol block; all "reported" values (none digitized) |
| `build_published_extracted.py` | script that parsed the downloaded files into `published_extracted.json` |
| `raw/SOURCES.txt` | URL of every downloaded file |
| `raw/dopamine/` | Dopamine data files, gin configs and runner at google/dopamine@1cba1f9 (Apache 2.0) |
| `raw/papers/` | paper PDFs (not committed: copyright; sha256 in `raw/papers_sha256.txt`; re-download from SOURCES.txt) |
| `pdc_study_multitask_extracted.json` | earlier pdc-study runs: study 2 multi-task (26 games, shared policy) and the 10M single-task "ars" study, each value with source file and line |
| `extract_pdc_study_multitask.py` | script that built it (read-only on inputs) |
| `out-original4/` | outputs of `scripts/ars/compare_hns.py` and `scripts/ars/train_last_iteration.py` (original four games) |
| `verify_comparison.py` | independent check (numpy/scipy, raw Dopamine files): 5 aggregates agree (max difference 1.1e-8, from 3-decimal rounding in the extracted Dopamine values) |

Reference table for every HNS: `../hns/atari_human_random_reference.json` (DQN Zoo atari_data.py @ 359945d).
Spot checks against sources (2026-11-30): 4 Dopamine C51 finals recomputed from the raw files (exact); Machado Table 9
DQN Breakout 200M 35.1; Rainbow Tables 5 and 6 Qbert (Distrib. DQN 15,035.9 / 16,956.0, column headers checked);
MuZero Table S1 Seaquest 999,976.52; MEME Tables 5/6 Asterix 861,780.67 / 843,493.60; 5 multi-task records against
their eval.jsonl lines (exact).
