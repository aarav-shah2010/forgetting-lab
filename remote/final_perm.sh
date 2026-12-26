M=er,lpr,lpr_new,derpp,lpr_der,mir,xlr,gate,total,cpr,cpr_add,agem,ewc,finetune; S=er,lpr,lpr_new,derpp,lpr_der,finetune; R="python experiments/e2_compare.py --final best.json --ne 2000"; mkdir -p results/final
$R --scn perm --methods $M --seeds 200-209 --out results/final/perm.jsonl && echo FINAL perm
$R --scn conflict --hp_from perm --methods $S,ewc --seeds 200-207 --out results/final/conflict.jsonl && echo FINAL conflict
$R --scn recur --T 9 --hp_from perm --methods $S,mir --seeds 200-207 --out results/final/recur.jsonl && echo FINAL recur
for b in 50 100 500 1000; do $R --scn perm --methods er,lpr,derpp,lpr_der,mir --seeds 200-207 --budget $b --out results/final/perm_b$b.jsonl && echo FINAL b$b; done
$R --scn perm --T 40 --n 100 --methods $S --seeds 200-205 --out results/final/perm_T40.jsonl && echo FINAL T40
