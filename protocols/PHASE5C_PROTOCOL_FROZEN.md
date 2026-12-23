# Phase 5-C および自然文200世界独立確証 事前凍結プロトコル

- 凍結日時: 2026-12-24（実行前に凍結）
- 対象モデル: `Qwen/Qwen2.5-7B-Instruct`（BF16, SDPA, RTX 5090）
- 固定介入設定: **`L16 H0` + `L17 H3`（再探索禁止）**、`β ∈ {1.3622, 2.00}`、非オラクル位置決定（Phase 5-A/5-B と完全同一）
- 統計手法: 世界単位 200,000回符号反転置換検定（両側 `p`）、20,000回ブートストラップ 95% CI、主要検定群への Holm-Bonferroni 多重比較補正

---

## 1. Phase 5-C 完結実験（`seed=202630`, 64世界 + 中立距離対照 64世界）

### 1.1 Part A：閉ループ逐次更新・`Context_Replace`・混合訂正タスク（64世界 = 128例）
Step 1 で初期誤解 `H0` を `E1` により訂正した後、Step 2 で以下の3種別を混合（各 21〜22世界）して評価する。
- **`Flip`（反転訂正）**: 2対象の属性が入れ替わる
- **`Partial`（部分訂正・別対象付け替え）**: 対象 `t0` の属性は維持し、もう一方の属性 `a1` を `t1` から無関係だった `d0` へ付け替える
- **`NoChange`（訂正不要・確認）**: Step 1 の対応がそのまま維持される

比較条件（固定 `L16 H0 + L17 H3`, `last2` 4.0 KiB, `β=2.0`）:
1. `NoEdit_BASE`: 過去V編集なし
2. `Context_Append`: `M1 + M2` の両方をKVキャッシュに保持
3. **`Context_Replace`**: 古い `M1` を破棄し、最新の `M2` のみをKVキャッシュに保持
4. `Iter_Overwrite_OpenLoop`: 未編集キャッシュから `M2` を生成し $V_2 = V_0 + \beta\Delta V_2$
5. **`Iter_Overwrite_ClosedLoop`**: **Step 1 の編集済みキャッシュ $V_1$ を参照した状態で `M2_cl` を自己生成**し、$V_2 = V_0 + \beta\Delta V_{2,\text{cl}}$
6. **`Iter_Cumulative_ClosedLoop`**: 同じく $V_1$ 参照下で `M2_cl` を生成し、$V_2 = V_1 + \beta\Delta V_{2,\text{cl}}$
7. **`Contam1_Overwrite_ClosedLoop`**: Step 1 に誤メモ `M1_wrong` を $V_1$ へ書き込んだ**汚染済みキャッシュを参照した状態で `M2_contam` を自己生成**し、$V_2 = V_0 + \beta\Delta V_{2,\text{contam}}$（生成メモ自体の汚染率と正答率回復を同時測定）
8. **`Contam1_Cumulative_ClosedLoop`**: 同条件で $V_2 = V_{1,\text{wrong}} + \beta\Delta V_{2,\text{contam}}$

全方式で End-to-End 計算時間（`ms/例`）、ピーク VRAM（`MiB`）、回答時保持KV容量（`tok / KiB`）を実測する。

### 1.2 Part B：同長中立テキストによる距離効果対照（Phase 5-A と同一 64世界 `seed=202620`）
`BASE`, `M_on`, `Neutral_SameLen`（`M_on` と厳密に同一トークン長の中立日本語文を質問直前に挿入）, `VEdit_2h_all_2.00`, `VEdit_2h_sent_last2_2.00` を比較し、`M_on` の悪化（`-3.91pt`）が「コンテキスト距離」によるものか「メモ内容の干渉」によるものかを分離する。

### 1.3 Phase 5-C 事前定義検定
- **Primary（Holm-Bonferroni 補正対象, 4検定）**:
  - `C1`: Step 2 `Iter_Overwrite_ClosedLoop - NoEdit_BASE`
  - `C2`: Step 2 `Iter_Overwrite_ClosedLoop - Context_Replace`（古いメモ破棄効果とV書き戻し固有効果の分離）
  - `C3`: Step 2 `Contam1_Overwrite_ClosedLoop - Contam1_Cumulative_ClosedLoop`（閉ループ汚染からの回復優位）
  - `C4`: Part B `M_on - Neutral_SameLen`（距離効果 vs 内容干渉の分離）
- **Secondary（記述・内訳報告）**: `Flip` / `Partial` / `NoChange` の3種別ごとの成績、閉ループ自己生成メモ `M2_cl` / `M2_contam` の正解率、End-to-End 時間およびピーク VRAM。

---

## 2. 自然文200世界 独立確証実験（`seed=202640`, 4カテゴリ × 各50世界 = 400例 / 3,200評価/条件）

- Phase 5-A（`phase2/run_phase5a_natural_prose.py`）のヘッド（`L16 H0 + L17 H3`）・`β ∈ {1.3622, 2.00}`・非オラクル位置決定（`prose_all`, `prose_sent_last2`）を一切変更せず、新規シード `seed=202640` で 200世界を実行する。
- **事前定義・主要検定群（Primary, 4検定に Holm-Bonferroni 補正を適用、family-wise $\alpha = 0.05$）**:
  - `P1`: `VEdit_2h_all_2.00 - BASE`（ACC）
  - `P2`: `VEdit_2h_sent_last2_2.00 - BASE`（ACC）
  - `P3`: `VEdit_2h_sent_last2_2.00` の `REL`（Phase 5-A 未達仮説 `H5A-1b` の独立追試）
  - `P4`: `VEdit_2h_all_2.00 - M_on`（メモ保持に対する V 書き戻し優位の直接検定）
- **事前定義・副次検定群（Secondary）**:
  - `S1`: `VEdit_2h_all_1.36 - BASE`（ACC）
  - `S2`: `VEdit_2h_sent_last2_2.00 - M_on`（ACC）
  - `S3`: `VEdit_2h_all_2.00 - Plain_Replay_noM`（ACC）
  - `S4`: `VEdit_2h_sent_last2_2.00 - Plain_Replay_noM`（ACC）
  - `S5`: 4カテゴリ別（各50世界）内訳および `probe1` / `probe2` 保全率（劣化 `< 2.0pt`）。
