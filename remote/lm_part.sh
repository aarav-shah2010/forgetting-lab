# lm_part.sh WINDOWS "SEEDS" "METHODS": sequential transformer finals; expects lm_tune.jsonl here
mkdir -p results/final; python -m experiments.e3_seq pick lm_tune.jsonl > picks_$1.txt; cat picks_$1.txt
for s in $2; do while read m lr; do case " $3 " in *" $m "*) python experiments/e3_lm.py seq --m $1 --methods $m --lrs $lr --seeds $s-$s --split test --out results/final/lmseq$1_${m}_$s.jsonl;; esac; done < picks_$1.txt; done; echo "LMPART $1 $2"
