mkdir -p results/e1 results/tune
for r in 100-103 104-107 108-111 112-115; do for s in rot perm class; do python experiments/e1_counterfactual.py --scale 1 --scn $s --seeds $r --out results/e1/s1_${s}_$r.jsonl; done; done; echo E1DONE
for s in class rot; do python experiments/e2_compare.py --scn $s --methods er,cpr,lpr,total,gate,mir,derpp,cpr_add,agem,ewc,finetune --seeds 0-3 --out results/tune/$s.jsonl; echo TUNED $s; done
