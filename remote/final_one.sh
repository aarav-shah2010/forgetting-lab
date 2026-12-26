s=$1; mkdir -p results/final
python experiments/e2_compare.py --final best_$s.json --ne 2000 --scn $s --methods er,lpr,lpr_new,derpp,lpr_der,mir,xlr,gate,total,cpr,cpr_add,agem,ewc,finetune --seeds 200-209 --out results/final/$s.jsonl && echo FINAL $s
