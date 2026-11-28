#!/bin/bash
# NMRNet を本研究と同じ分割で fine-tune する（2026-11-21）。設定は NMRNet の script/finetune_5cv.sh の既定値（lr 1e-4、batch 16、warmup 0.06、
# loss atom_regloss_mse、arch unimol_large、gaussian kernel、fp16）に合わせ、次だけ変えた：
#   分割を predefine（train=fold0〜2、valid=fold3）に、選ぶ原子を C または H に、事前学習の重みを Uni-Mol の mol_pre_all_h_220816.pt
#   （論文の液体 NMR と同じ）に、最良モデルの基準を valid_mae に、エポック数を引数に、seed を引数に。max-atoms は既定の 512 のまま（17 分子の最大 278 原子より大きい）。
# 使い方: finetune.sh <13C|1H> <seed> <epochs> <gpu> [extra unicore args]
NUC=$1; SEED=$2; EPOCH=$3; GPU=$4; shift 4
# 2026-11-22：著者の液体 NMR の学習済みモデル（Zenodo の weights.zip のフォルダ名とチェックポイントの args）に合わせられるよう、学習率と損失を環境変数で変えられるようにした
LR=${LR:-1e-4}; LOSS=${LOSS:-atom_regloss_mse}; TAG=${TAG:-}
EL=$([ "$NUC" = "13C" ] && echo C || echo H)
R=~/qm9nmr/external/NMRNet; D=${NMRNET_DATA:-./nmrnet_data}/$NUC;   # LMDB は実際の大きさに詰め直した data_c を、ローカルディスクに写して使う（ホームは NFS で、data のままだと検証中に MapResizedError が出た、2026-11-21）
 OUT=~/qm9nmr/nmrnet/runs/${NUC}_s${SEED}_ep${EPOCH}${TAG}
mkdir -p $OUT; cd $OUT   # 2026-11-22：Uni-Core はチェックポイントを作業フォルダに checkpointN.pt.tmp として書いてから移すので、同じフォルダで並べると取り合いで落ちる。作業フォルダを学習ごとに分ける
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
