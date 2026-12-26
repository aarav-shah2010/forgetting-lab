for s in perm class rot mixed_shift; do python experiments/e2_compare.py --scn $s --methods xlr --seeds 0-3 --out results/tune/xlr_$s.jsonl; echo TUNED xlr $s; done
