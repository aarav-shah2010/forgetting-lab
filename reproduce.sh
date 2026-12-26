#!/bin/bash
# ./reproduce.sh          tests, then every table, figure and dashboard from the stored results (about a minute)
# ./reproduce.sh full     also reruns every experiment (hours on one core; the recorded runs used two free Colab CPU sessions)
set -e; cd "$(dirname "$0")"; source ./env.sh
if [ "$1" = full ]; then
  mkdir -p results/e1 results/tune results/final results/final_lm
  for x in "1 100-103" "1 104-107" "1 108-111" "1 112-115" "10 100-103" "10 104-107"; do set -- $x; for s in rot perm class; do $PY -m experiments.e1_counterfactual --scale $1 --scn $s --seeds $2 --out results/e1/s$1_${s}_$2.jsonl; done; done
  M=er,lpr,mir,derpp,total,cpr,cpr_add,gate,xlr,agem,ewc,finetune; A=$M,lpr_new,lpr_der
  for s in rot perm class mixed_shift; do
    $PY -m experiments.e2_compare --scn $s --methods $M --lrs .02,.05,.1,.2,.4,.8 --seeds 0-3 --out results/tune/all_$s.jsonl
    $PY -m experiments.e2_compare --scn $s --methods lpr_new,lpr_der --lrs .05,.1,.2,.4,.8 --seeds 0-3 --out results/tune/new_$s.jsonl; done
  $PY -m experiments.e2_tune_table; F="$PY -m experiments.e2_compare --final results/best.json --ne 2000"; S=er,lpr,lpr_new,derpp,lpr_der,finetune
  for s in rot perm class mixed_shift; do $F --scn $s --methods $A --seeds 200-209 --out results/final/$s.jsonl; done
  $F --scn conflict --hp_from perm --methods $S,ewc --seeds 200-207 --out results/final/conflict.jsonl
  $F --scn recur --T 9 --hp_from perm --methods $S,mir --seeds 200-207 --out results/final/recur.jsonl
  for b in 50 100 500 1000; do $F --scn perm --methods er,lpr,derpp,lpr_der,mir --seeds 200-207 --budget $b --out results/final/perm_b$b.jsonl; done
  $F --scn perm --T 40 --n 100 --methods $S --seeds 200-205 --out results/final/perm_T40.jsonl
  $PY -m experiments.e3_lm cf --seeds 0-5 --n 16 --out results/lm_cf.jsonl; $PY -m experiments.e3_lm seq --out results/lm_tune.jsonl
  $PY -m experiments.e3_seq pick results/lm_tune.jsonl | while read m lr; do for b in 512 64; do $PY -m experiments.e3_lm seq --m $b --methods $m --lrs $lr --seeds 10-14 --split test --out results/final_lm/lmseq${b}_$m.jsonl; done; done
  $PY -m experiments.e4_profile results/e4.jsonl 8
fi
for t in core reach methods theory; do $PY -m unittest tests.test_$t & done; wait
for m in e1_confirm e1_within h12_transfer e2_final; do $PY -m experiments.$m > results/$m.log; done
$PY -m experiments.e3_analyze results/lm_cf.jsonl > results/lm.log; $PY -m experiments.e3_seq table > results/lm_seq.log; $PY -m experiments.survival; $PY -m experiments.figures; $PY -m experiments.paper_tables; $PY dashboard/build.py
if command -v pdflatex >/dev/null; then (cd paper; for i in 1 2 3; do pdflatex -interaction=nonstopmode main >/dev/null; [ $i = 1 ] && bibtex main >/dev/null; done; rm -f main.aux main.log main.blg main.out); echo "paper/main.pdf built"; else echo "pdflatex not found: paper not rebuilt"; fi
