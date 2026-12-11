#!/bin/bash
# Fine-tune NMRNet on the same splits as this work (2026-11-21). Settings follow the defaults of NMRNet's script/finetune_5cv.sh (lr 1e-4, batch 16, warmup 0.06,
# loss atom_regloss_mse, arch unimol_large, gaussian kernel, fp16), with only these changes:
#   split set to predefine (train=fold0-2, valid=fold3), selected atoms set to C or H, pretrained weights set to Uni-Mol's mol_pre_all_h_220816.pt
#   (same as the paper's liquid NMR), best-model criterion set to valid_mae, epochs and seed given as arguments. max-atoms stays at the default 512 (larger than the max of 278 atoms among the 17 molecules).
# Usage: finetune.sh <13C|1H> <seed> <epochs> <gpu> [extra unicore args]
NUC=$1; SEED=$2; EPOCH=$3; GPU=$4; shift 4
# 2026-11-22: learning rate and loss can be changed via environment variables to match the authors' trained liquid NMR model (folder names in Zenodo weights.zip and checkpoint args)
LR=${LR:-1e-4}; LOSS=${LOSS:-atom_regloss_mse}; TAG=${TAG:-}
EL=$([ "$NUC" = "13C" ] && echo C || echo H)
R=~/qm9nmr/external/NMRNet; D=${NMRNET_DATA:-./nmrnet_data}/$NUC;   # use data_c (LMDB compacted to its actual size) copied to local disk (home is NFS; with data as-is, MapResizedError occurred during validation, 2026-11-21)
 OUT=~/qm9nmr/nmrnet/runs/${NUC}_s${SEED}_ep${EPOCH}${TAG}
mkdir -p $OUT; cd $OUT   # 2026-11-22: Uni-Core writes checkpoints to the working directory as checkpointN.pt.tmp before moving them, so parallel runs in the same directory collide and crash. Use a separate working directory per run
export CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=1
PY=~/miniconda3/envs/nmrnet_env/bin
$PY/python $PY/unicore-train $D --user-dir $R/uninmr --train-subset train --valid-subset valid \
  --num-workers 4 --ddp-backend=c10d --task uninmr --loss $LOSS --arch unimol_large \
  --optimizer adam --adam-betas '(0.9, 0.99)' --adam-eps 1e-6 --clip-norm 1.0 \
  --lr-scheduler polynomial_decay --lr $LR --warmup-ratio 0.06 --max-epoch $EPOCH --batch-size 16 \
  --update-freq 1 --seed $SEED --fp16 --fp16-init-scale 4 --fp16-scale-window 256 \
  --num-classes 1 --pooler-dropout 0.0 \
  --finetune-from-model ~/qm9nmr/nmrnet/weights/mol_pre_all_h_220816.pt --dict-name dict.txt \
  --log-interval 100 --log-format simple --validate-interval 1 --keep-last-epochs 1 --save-interval 1 \
  --save-dir $OUT --best-checkpoint-metric valid_mae \
  --selected-atom $EL --split-mode predefine --gaussian-kernel --atom-descriptor 0 "$@" 2>&1 | tee -a $OUT/train.log
