until grep -q "^mir 0.003 0 final" /content/lab3/results/*.log; do sleep 10; done; sleep 2
mkdir -p results/final; python -m experiments.e3_seq pick /content/lab3/results/lm_tune.jsonl | tee picks.txt
for s in 10 11 12 13 14; do while read m lr; do python experiments/e3_lm.py seq --m 512 --methods $m --lrs $lr --seeds $s-$s --split test --out results/final/lmseq512_${m}_$s.jsonl; done < picks.txt; done; echo LMFINAL512
for s in 10 11 12; do while read m lr; do [ $m = finetune ] || python experiments/e3_lm.py seq --m 64 --methods $m --lrs $lr --seeds $s-$s --split test --out results/final/lmseq64_${m}_$s.jsonl; done < picks.txt; done; echo LMFINAL64
