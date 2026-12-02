set -e
cd ~/ae-pdc/run/hns-arx/f1202
P=/data/user_data/vineethb/pdc-study/ars/venv/bin/python
ARX=/data/user_data/vineethb/pdc-study/arx/runs; ARS=/data/user_data/vineethb/pdc-study/ars/runs
O=out; rm -rf $O; mkdir -p $O
env MPLBACKEND=Agg $P -I analyze_arx.py --manifest run_manifest.json --arx $ARX --ars $ARS --out $O/analysis > $O/analyze.log 2>&1; tail -3 $O/analyze.log
$P -I hns_iqm.py --manifest run_manifest.json --ref atari_human_random_reference.json --runs $ARX --out $O/hns --phase 1; echo hns ok
$P -I train_last_iteration.py --manifest run_manifest.json --runs $ARX --out $O/train_last_iter.csv; echo train ok
$P -I compare_hns.py --ref atari_human_random_reference.json --published published_extracted.json --multitask pdc_study_multitask_extracted.json --ours-eval $O/hns/hns_per_run.csv --ours-train $O/train_last_iter.csv --out $O/cmp; cp $O/train_last_iter.csv $O/cmp/; echo cmp ok
$P -I behavior_effects.py --data $O/analysis/data.json --runs $ARX --out $O/behavior
echo ==== VERIFY; $P -I verify_interim.py $O
echo ==== VERIFY_COMPARISON; $P -I comparators/verify_comparison.py comparators $O/cmp
echo ==== GRID; env MPLBACKEND=Agg $P -I curve_grid.py --manifest run_manifest.json --arx $ARX --ars $ARS --out $O/grid --phase 1
echo ==== ALLDONE
