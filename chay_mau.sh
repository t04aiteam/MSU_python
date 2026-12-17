#!/bin/bash
# Chay bo mau sample_data (CPU) -> ket_qua_mau/, roi doi sanh. PY=duong/dan/python neu khong dung python mac dinh.
set -e
cd "$(dirname "$0")"
PY=${PY:-python}
export MSU_ORT_THREADS=${MSU_ORT_THREADS:-8} OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MPLBACKEND=Agg
K=ket_qua_mau
rm -rf $K && mkdir -p $K/rolled_img $K/scores && cp sample_data/*_rolled.bmp $K/rolled_img/
$PY chay.py rolled $K/rolled_img $K/gallery - > $K/log_rolled.txt 2>&1
for n in good bad ugly; do
  $PY chay.py latent sample_data/${n}_latent.bmp $K/latent_tpl - > $K/log_latent_$n.txt 2>&1
done
[ -x matching/match ] || make -C matching
(cd matching && ./match -c ./codebook_EmbeddingSize_96_stride_16_subdim_6.dat -s ../$K/scores/ -g ../$K/gallery -ldir ../$K/latent_tpl > ../$K/log_match.txt 2>&1)
for f in $K/scores/*.csv; do echo "== $f"; cat "$f"; done
