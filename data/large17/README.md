# 大きな 17 分子の構造と遮蔽定数

論文の Table 2 に示した、外挿の評価に用いた重原子数 25〜136 の 17 分子の DFT 最適化構造と等方遮蔽定数です。計算はすべて Gaussian 16 Revision A.03、気相、中性の一重項で行いました。

| ファイル | 内容 |
|---|---|
| `structures/<分子>_opt_final.xyz` | B3LYP-D3(BJ)/6-31G(2df,p) で最適化した構造（単位は Å）。B3LYP-D3(BJ)/6-31G* で最適化したあと、このレベルで再最適化した |
| `shielding_large17.csv` | 上の構造で計算した等方遮蔽定数（mPW1PW91/6-311+G(2d,p)、GIAO、単位は ppm）。列は molecule、atom_index、element、sigma_iso_ppm |

- `molecule` は Table 2 の分子名です。ファイル名では空白を `_` に、β と γ を `beta` と `gamma` に置き換え、Cucurbit[7]uril は `Cucurbit7uril` としました。
- `atom_index` は 1 から数え、同じ分子の xyz ファイルの原子の順番と一致します。
- 17 分子の合計は ¹³C が 904 原子、¹H が 1,298 原子です。
