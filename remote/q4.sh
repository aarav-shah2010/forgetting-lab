A=er,lpr,mir,derpp,total,cpr,cpr_add,gate,xlr,agem,ewc,finetune
for s in SCN; do
python experiments/e2_compare.py --scn $s --methods lpr_new,lpr_der --lrs .05,.1,.2,.4,.8 --seeds 0-3 --out results/tune/new_$s.jsonl
python experiments/e2_compare.py --scn $s --methods $A --lrs .4,.8 --seeds 0-3 --out results/tune/hi_$s.jsonl; echo HIDONE $s; done
