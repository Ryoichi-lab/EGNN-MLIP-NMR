#!/bin/bash
# 学習した NMRNet で各集合を推論する（2026-11-21）。設定は NMRNet の finetune_5cv.sh の推論部分と同じ（fp16、batch 16）。
# 使い方: infer.sh <13C|1H> <seed> <epochs> <gpu>  ->  runs/<run>/infer/<集合>/*.out.pkl
NUC=$1; SEED=$2; EPOCH=$3; GPU=$4
EL=$([ "$NUC" = "13C" ] && echo C || echo H)
RUN=~/qm9nmr/nmrnet/runs/${NUC}_s${SEED}_ep${EPOCH}${TAG:-}; cd ~/qm9nmr/external/NMRNet   # TAG=_authorcfg で著者設定の学習を推論する（2026-11-23）
export CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=1
for S in fold4 ext_pyrimidinone ext_40drugs ext_GDB ext_12drugs ext_PAH large17; do
  ~/miniconda3/envs/nmrnet_env/bin/python ./uninmr/infer.py --user-dir ./uninmr ${NMRNET_DATA:-./nmrnet_data}/${NUC}_${S} --valid-subset valid \
    --results-path $RUN/infer/$S --saved-dir $RUN --num-workers 4 --ddp-backend=c10d --batch-size 16 \
    --task uninmr --loss atom_regloss_mse --arch unimol_large --dict-name dict.txt --path $RUN/checkpoint_best.pt \
    --fp16 --fp16-init-scale 4 --fp16-scale-window 256 --log-interval 50 --log-format simple --required-batch-size-multiple 1 \
    --selected-atom $EL --gaussian-kernel --atom-descriptor 0 --split-mode infer > $RUN/infer_$S.log 2>&1
  if ! ls $RUN/infer/$S/*.out.pkl >/dev/null 2>&1; then   # GPU のメモリが足りないときは CPU（fp32）でやり直す
    CUDA_VISIBLE_DEVICES="" ~/miniconda3/envs/nmrnet_env/bin/python ./uninmr/infer.py --user-dir ./uninmr ${NMRNET_DATA:-./nmrnet_data}/${NUC}_${S} --valid-subset valid \
      --results-path $RUN/infer/$S --saved-dir $RUN --num-workers 0 --ddp-backend=c10d --batch-size 16 \
      --task uninmr --loss atom_regloss_mse --arch unimol_large --dict-name dict.txt --path $RUN/checkpoint_best.pt --cpu \
      --log-interval 50 --log-format simple --required-batch-size-multiple 1 \
      --selected-atom $EL --gaussian-kernel --atom-descriptor 0 --split-mode infer > $RUN/infer_${S}_cpu.log 2>&1
    echo "$S CPU で推論"
  fi
  echo "$S $(ls $RUN/infer/$S)"
done
