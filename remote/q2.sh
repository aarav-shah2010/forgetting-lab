mkdir -p results/e1 results/tune
python experiments/e2_compare.py --scn perm --methods er,cpr,lpr,total,gate,mir,derpp,cpr_add,agem,ewc,finetune --seeds 0-3 --out results/tune/perm.jsonl; echo TUNED perm
for r in 100-103 104-107; do for s in rot perm class; do python experiments/e1_counterfactual.py --scale 10 --scn $s --seeds $r --out results/e1/s10_${s}_$r.jsonl; done; done; echo E1DONE
python experiments/e2_compare.py --scn mixed_shift --methods er,cpr,lpr,total,gate,mir,derpp,cpr_add,agem,ewc,finetune --seeds 0-3 --out results/tune/mixed_shift.jsonl; echo TUNED mixed_shift
