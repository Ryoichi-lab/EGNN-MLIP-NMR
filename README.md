# EGNN-MLIP-NMR

事前学習済みの機械学習ポテンシャル（MLIP）から得た局所記述子を、E(n) 等変グラフニューラルネットワーク（EGNN）のノード特徴とエッジ特徴に組み込み、原子ごとの ¹³C と ¹H の NMR 等方遮蔽定数を予測するモデル（EGNN-MLIP）の学習と評価のコードです。

## Data and Code Availability

EGNN-MLIP の学習と評価に用いたコードは、本リポジトリ（https://github.com/Ryoichi-lab/EGNN-MLIP-NMR）で公開します。eSEN、UMA、MACE-OFF の記述子については、公開されている学習済みモデルから記述子を抽出するスクリプトを含めます。PFP は Matlantis で提供されており、利用にはライセンスが必要なため、PFP 記述子の抽出スクリプトは含めません。QM9NMR と外部データセットは、原著論文の配布データから入手できます。NMRNet の学習には、著者らが公開しているコードを用いました。

- QM9NMR、40drugs、GDB、12drugs：Gupta et al., *Mach. Learn.: Sci. Technol.* **2**, 035010 (2021)
- pyrimidinone：Das, S.; Ramakrishnan, R. *J. Chem. Phys.* **164**, 044106 (2026)
- NMRNet：https://github.com/Colin-Jay/NMRNet 、事前学習の重み `mol_pre_all_h_220816.pt`（https://github.com/deepmodeling/Uni-Mol/releases/download/v0.1/mol_pre_all_h_220816.pt）

## 構成

| フォルダ | 内容 |
|---|---|
| `descriptors/` | 記述子の抽出。eSEN（`extract_esen_all_L.py`、OMol25 の `esen_md_direct_all.pt`）、UMA（`extract_uma_qm9nmr.py`、`extract_uma_sets.py`、`uma-s-1p2p1`）、MACE-OFF（`build_maceoff_desc.py`、MACE-OFF23 small）、SOAP と ACSF（`compute_local_desc.py`、`compute_local_mol.py`） |
| `graphs/` | グラフの作成。`make_graph_{13C,1H}_baseline.py` が核種ごとの 5 分割（KFold、seed 42）を決め、ほかのスクリプトはこの分割をそのまま使う。PFP 用の `make_graph_*_pfpv8.py` は、別に用意した PFP 記述子のファイルを読むだけで、記述子は計算しない |
| `train/` | 学習。`EGNN_holdout.py`（fold 0〜2 で訓練、fold 3 で検証、fold 4 でテスト。`--variant` でモデルを選ぶ） |
| `eval/` | 評価。r_max の算出（`step1_rmax.py`）、QM9NMR テスト集合と外部集合・17 分子の評価（`step2_eval_*.py`）、論文の数値の集計（`make_results_final.py`） |
| `nmrnet/` | NMRNet の比較用の学習。EGNN と同じ分割の LMDB を作り（`extract_sets.py`、`write_lmdb.py`）、NMRNet のコードで微調整と推論を行う（`finetune.sh`、`infer.sh`） |

スクリプト内のパスは、作成した計算機の配置のままです。使う環境に合わせて書き換えてください。

## 環境

- EGNN の学習と推論、eSEN と MACE-OFF の記述子：PyTorch、PyTorch Geometric、fairchem-core、mace-torch
- UMA の記述子：fairchem-core（UMA 対応版）
- SOAP と ACSF：DScribe
