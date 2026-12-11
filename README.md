# EGNN-MLIP-NMR

事前学習済みの機械学習ポテンシャル（MLIP）から得た局所記述子を、E(n) 等変グラフニューラルネットワーク（EGNN）のノード特徴とエッジ特徴に組み込み、原子ごとの ¹³C と ¹H の NMR 等方遮蔽定数を予測するモデル（EGNN-MLIP）の学習と評価のコードです。

## Data and Code Availability

EGNN-MLIP の学習と評価に用いたコードは、本リポジトリ（https://github.com/cheminfo-waseda/EGNN-MLIP-NMR）で公開します。eSEN、UMA、MACE-OFF の記述子については、公開されている学習済みモデルから記述子を抽出するスクリプトを含めます。PFP は Matlantis で提供されており、利用にはライセンスが必要なため、PFP 記述子の抽出スクリプトは含めません。本研究で計算した 17 分子の最適化構造と等方遮蔽定数は、[`data/large17`](./data/large17) に収録しています。QM9NMR と外部データセットは、原著論文の著者らが https://moldis-group.github.io/qm9nmr/ で配布しています。NMRNet の学習には、著者らが公開しているコードを用いました。

- QM9NMR、40drugs、GDB、12drugs：Gupta et al., *Mach. Learn.: Sci. Technol.* **2**, 035010 (2021)
- pyrimidinone：Das, S.; Ramakrishnan, R. *J. Chem. Phys.* **164**, 044106 (2026)
- NMRNet：https://github.com/Colin-Jay/NMRNet 、事前学習の重み `mol_pre_all_h_220816.pt`（https://github.com/deepmodeling/Uni-Mol/releases/download/v0.1/mol_pre_all_h_220816.pt）

## 処理の流れとスクリプト

論文の方法の順に、使うスクリプトを示します。手順 1〜5 は ¹³C と ¹H で同じスクリプトを使い、`--nucleus 13C|1H` などで核種を切り替えます。

| 手順 | 論文での内容 | スクリプト |
|---|---|---|
| 1. データ分割 | 対象核種の原子を含まない分子を除き、核種ごとに分子単位で 5 分割（KFold、seed 42）する。記述子なしのベースライン（one-hot 5 次元＋幾何特徴 4 次元、エッジは距離）のグラフも作る | `graphs/make_graph_13C_baseline.py`、`graphs/make_graph_1H_baseline.py` |
| 2. 記述子の抽出 | QM9NMR の全分子について原子ごとの記述子を求める。eSEN（OMol25 の `esen_md_direct_all.pt`、最終層の l=0、128 次元）、UMA（`uma-s-1p2p1`、l=0、128 次元）、MACE-OFF23 small（192 次元）、SOAP と ACSF。PFP 記述子は別途 Matlantis で求めた | `descriptors/extract_esen_all_L.py`、`descriptors/extract_uma_qm9nmr.py`、`descriptors/build_maceoff_desc.py`、`descriptors/compute_local_desc.py` |
| 3. 記述子つきのグラフ | 手順 1 の分割をそのまま使い、ノード特徴に記述子を加え、エッジ特徴に記述子から計算した量を加える。eSEN は分子の対応表を先に作る | `graphs/build_esen_mapping_v2.py` → `graphs/make_graph_esen.py`、`graphs/make_graph_uma12.py`、`graphs/make_graph_maceoff.py`、`graphs/make_graph_{13C,1H}_soap.py`、`graphs/make_graph_{13C,1H}_acsf.py`、`graphs/make_graph_{13C,1H}_pfpv8.py`（PFP 記述子のファイルを読むだけ） |
| 4. 局所的なベースライン | 5 Å 以内の原子対だけをエッジにしたグラフを作る。cut5 は幾何特徴 4 つをすべて使い、local5 は最近接の原子までの距離と 3 Å 以内の原子数の 2 つだけを使う | `graphs/make_baseline_cut5_graphs.py` |
| 5. 学習 | fold 0〜2 で訓練、fold 3 で検証、fold 4 をテストにする。閾値（¹³C −50 ppm、¹H 0 ppm）による除外は分割の後に各集合で行う。seed 42 と 43 の 2 回 | `train/EGNN_holdout.py --nucleus 13C --variant <変種> --seed 42`（変種は `baseline`、`esen_v2`、`uma12`、`maceoff`、`pfpv8`、`soap`、`acsf`、`baseline_cut5`、`baseline_local5` など） |
| 6. r_max の決定 | 訓練集合の分子内の最大原子間距離 r_max を核種ごとに求める | `eval/step1_rmax.py`、`eval/step1b_rmax_esen.py` |
| 7. 外部集合と 17 分子の記述子とグラフ | 外部 4 集合と 17 分子について、手順 2 と同じモデルで記述子を求め、グラフを作る | `graphs/make_graph_case_studies.py`、`case_studies/13_esen_ood.py`（eSEN）、`case_studies/11_maceoff_ood.py`（MACE-OFF）、`descriptors/extract_uma_sets.py`（UMA）、`descriptors/compute_local_ood.py`（外部集合の SOAP・ACSF）、`descriptors/compute_local_mol.py`（17 分子の SOAP・ACSF）、`case_studies/eval_molecule.py`（17 分子の eSEN・MACE-OFF） |
| 8. 評価 | r_max 以下の原子対だけをエッジにして推論し、QM9NMR テスト集合、外部集合、17 分子の MAE と R² を求める。QM9 と同一の分子は外部集合から除く | `eval/step2_eval_qm9.py`、`eval/step2_eval_mol.py`、`eval/step31_eval_geo24.py`、`case_studies/15_qm9_overlap.py`（QM9 との重複） |
| 9. 訓練原子数 10 万での比較 | 訓練の炭素原子を 10 万に絞ったモデルで評価する | `eval/step10_rmax_100k.py`、`eval/step11_eval_100k.py`、`eval/step11b_r2_100k.py` |
| 10. NMRNet | 手順 1 の分割と手順 5 の除外を使って LMDB を作り、著者らのコードで微調整と推論を行う | `nmrnet/extract_sets.py` → `nmrnet/write_lmdb.py` → `nmrnet/finetune.sh` → `nmrnet/infer.sh` → `nmrnet/collect_nmrnet.py` → `nmrnet/make_nmrnet_tables.py` |
| 11. 集計 | 分割と除外の分子数、論文の表の数値をまとめる | `eval/step23_excluded_and_splits.py`、`eval/make_results_final.py` |

`case_studies/` の `6_per_molecule_ood.py`、`12_impg2_external.py`、`16_ood_seeds.py` は、手順 7〜9 のスクリプトが読み込む共通の関数です。スクリプト内のパスは、作成した計算機の配置のままです。使う環境に合わせて書き換えてください。

## 環境

- EGNN の学習と推論、eSEN と MACE-OFF の記述子：PyTorch、PyTorch Geometric、fairchem-core、mace-torch
- UMA の記述子：fairchem-core（UMA 対応版）
- SOAP と ACSF：DScribe
