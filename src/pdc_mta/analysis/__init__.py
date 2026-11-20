"""Analysis of harvested Phase 2 run folders (report 01). numpy/scipy/matplotlib only; never imports JAX.

- `stats.py`: IQM, the stratified bootstrap (rliable's method), probability of improvement, win counts.
- `runs.py`: the run-folder reader (restart dedupe, PARTIAL status, HNS recomputed from raw scores).
The report itself (tables, JSON, figures, CLI) is `pdc_mta/report01.py`.
"""
