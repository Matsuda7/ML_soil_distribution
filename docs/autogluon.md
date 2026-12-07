# AutoGluonによる地盤物性の推定

AutoGluon Tabular 1.4.0を使い、φの元になるSPT N値、有効粘着力 c′、湿潤・乾燥単位体積重量 γ の回帰モデルを学習します。既存の `config/model.jsonc` の `model` に `autogluon` を設定するか、各コマンドに `--model autogluon` を渡します。

## ステージと入力

| ステージ | 役割と入出力 |
| --- | --- |
| `01_collect_data.py` | ボーリング、土質試験、地形、地質、地盤属性などの原データを確認します。 |
| `02_prepare_data.py` | 観測位置、深度、目的変数、地形・地質説明変数を持つ表を作ります。AutoGluonはXGBoostと同じ表を使います。 |
| `03_train_validate.py` | 既存の観測表を読み、孔単位で分割し、AutoGluonに学習表と明示的な検証表を渡します。保存先は `results/YYYYMMDD/<対象>/` です。 |
| `04_create_distributions.py` | 保存モデルを読み込み、既存の格子前処理、補正、分布出力と描画を実行します。 |

学習表の場所は `data/training/xgboost/` 以下の `phi/model_dataset.csv`、`c/model_A/model_dataset.csv`、`gamma/{wet,dry}.csv` です。目的変数はφ用の `n_value`、cとγの `target` です。説明変数は各対象の `features.jsonc`、深度とN=50の採否は `config/model.jsonc`、格子とマスクは既存の空間設定、データ分割は既存の共通・対象別検証設定を参照します。

数値は浮動小数点、地質などのカテゴリは pandas の category 型で渡し、AutoGluonが欠損処理と特徴量変換を学習します。孔IDは分割と記録に使います。N値の範囲・深度フィルタ、c′の試験種別と対象抽出、単位体積重量の密度換算は既存データ処理に従います。

φ評価の5-foldと各foldの内部検証はXGBoostと同じ分割です。分布用φモデルは独立に1回学習し、全観測から孔単位の検証集合を別途確保します。cとγでは既存の孔単位ホールドアウトで学習した predictor を分布に使用します。TabPFNとの比較は、cの入力データと検証設定が一致する場合に分割が一致します。AutoGluonの外部指標は既存の物性補正後の予測で計算します。φのXGBoost CVは検証後に外側の学習孔で再学習するため、AutoGluonと比較するときは分割の一致と学習手順の差を考慮してください。

## 設定

| JSONC | 主な項目 |
| --- | --- |
| [train.jsonc](../config/AutoGluon/train.jsonc) | 評価指標はRMSE（既定）、MAE、R²。学習ごとの秒数、CPU/GPU数、メモリ、シード、評価区分と出力を設定できます。回帰、`medium_quality`、順次学習に対応します。分割のシードは共通検証設定を使います。AutoGluon自身が固定シードを設定するモデルもあります。 |
| [model_ensemble.jsonc](../config/AutoGluon/model_ensemble.jsonc) | LightGBM（GBM）、CatBoost（CAT）、XGBoost（XGB）、Random Forest（RF）、Extra Trees（XT）、k近傍（KNN）、PyTorchネット（NN_TORCH）は既定で有効です。追加依存を導入した場合にFASTAIを有効化できます。`hyperparameters` はモデル既定値を使う `{}`、個別の辞書、または複数候補の辞書配列です。 |
| [predict.jsonc](../config/AutoGluon/predict.jsonc) | `best` は検証最良、`specified` はモデル名指定、`all` は推論可能な全候補を出力します。バッチ行数（既定10000）、メモリ常駐（既定有効、上限比率0.4）、座標・深度・補正前後の出力、ログ・設定の保存を指定できます。 |

バギング、スタッキング、重み付きアンサンブル、HPO、全データ再学習は無効です。これらを有効化すると設定エラーになります。拡張時は設定検証と fit 引数の組み立てを `module/autogluon_config.py` で更新し、孔単位の分離と外部テストの独立性を再検証します。

γの地理特徴モデルは `distribution_model=no_n` を使用します。`predicted_n`、γのN比較シナリオ、独立の `--stage compare` は従来のXGBoost経路にあります。cでN値を特徴にする場合は完成したφ分布を指定できます。cの評価はそのN分布を前提とし、N分布を作った上流モデルとcのテスト孔の独立性は保証されません。

## 出力

精度の既定出力は棒グラフです。指標や行別予測の明細CSVが必要な場合は `save_metrics` または `save_predictions` を有効にします。

| ファイル | 内容 |
| --- | --- |
| `evaluation_scores.png` | 未学習孔と分布用モデルの全観測に対するMAE・RMSE・R²を比較する3段の棒グラフ。全観測には学習行を含みます。 |
| `metrics.csv`、`fold_metrics.csv` | モデル・分割別の件数、R²、RMSE、MAE、学習・推論時間。φはOOF集計と観測行カバー率も保存します。候補が一部のfoldで失敗した場合や各foldの最良モデルだけを評価した場合はカバー率が下がります。 |
| `leaderboard.csv` | AutoGluon内部の検証スコアと時間。内部のエラー指標は順位付け用に符号が反転しています。外部テストの指標は `metrics.csv` を参照します。 |
| `split_assignments.csv`、`{train,validation,test}_predictions.csv`、`oof_predictions.csv` | 観測行の割り当て、実測値、補正前後の予測、残差（実測−補正後予測）。OOFはφの外部テスト評価を有効にした場合に保存します。 |
| `feature_importance.csv` | 検証集合上のPermutation Importance。元の特徴量、最大5000行、5回のシャッフル、評価指標とfoldを記録します。 |
| `model_status.csv` | 候補ごとの成功、失敗、スキップ。失敗時はAutoGluonの例外、未実行候補の詳細は学習ログを参照します。 |
| `model/`、`evaluation/fold_*/model/` | 分布用predictorとφの外部CV用predictor。04が読み込むのは `model/` です。 |
| `*.jsonc`、`resolved_config.json`、`environment.json`、各ログ | 設定の控え、解決済み条件、依存バージョン、Gitコミットと作業ツリーの変更有無、CPU/GPU、処理記録。 |

推論結果は `grid/` 以下の既存形式です。φは N のチャンクCSV、Nとφの画像、φ行列を出力し、従来のN値範囲とφ換算式、描画用マスクを使用します。cとγは既存のマスク適用、行列・地図仕様を使います。補正前の値はチャンクCSVの追加列です。`all` では最良モデルを通常の `grid/`、残りを `grid/models/NN/` に保存します。実際のモデル名とパスの対応は `run_summary.json` に記録されます。φの結果をcへ渡すには座標と補正済みNの保存を有効にしてください。

## ローカル実行

Python 3.12の専用環境を用意します。AutoGluon 1.4.0が要求するライブラリ範囲と既存の地理処理依存は [requirements-autogluon.txt](../requirements-autogluon.txt) からインストールします。CPUだけで運用する場合は、PyTorchのCPU版を先に導入できます。

```bash
bash scripts/setup_environment.sh autogluon
source .venvs/autogluon/bin/activate
python -m unittest discover -s tests -p test_autogluon_backend.py

python 03_train_validate.py --model autogluon --targets phi
python 04_create_distributions.py --model autogluon --targets phi
python 03_train_validate.py --model autogluon --targets c
python 04_create_distributions.py --model autogluon --targets c
python 03_train_validate.py --model autogluon --targets gamma --gamma-kind wet
python 04_create_distributions.py --model autogluon --targets gamma --gamma-kind wet
```

学習表が未作成の場合は対象の02を実行します。`--gamma-kind dry` で乾燥重量に切り替えられます。04は対象と手法が一致する最新の学習済みrunを選びます。比較対象を固定するには `config/pipeline.jsonc` の `reuse_runs` でrunを指定します。同日に同じ対象を学習すると、従来どおり以前のrunが日付ディレクトリの `archive/` に移ります。

## orcaのPBS実行

orcaのリポジトリ直下で、既存のローカル `go.sh` を初回だけ退避してから更新します。

```bash
if [ -e go.sh ] && ! git ls-files --error-unmatch go.sh >/dev/null 2>&1; then
    mv -- go.sh "go.sh.local.$(date +%Y%m%d-%H%M%S)"
fi
git pull --ff-only
mkdir -p stdout stderr
```

`config/model.jsonc` の `model` を `autogluon`、`xgboost`、または `tabpfn` に設定し、`config/pipeline.jsonc` で対象と工程を選びます。TabPFNを使う場合は対象を `c` にします。投入は次のコマンドです。

```bash
qsub go.sh
```

PBSスクリプトは提示されたTORQUE設定の `nodes=1:ppn=128:same03`、`walltime=500:00:00`、標準出力・標準エラーの保存先を使います。作業場所は投入元の `PBS_O_WORKDIR` です。`OMP_NUM_THREADS` には割当スロット数を設定します。実際の学習並列度は各手法の設定にも従います。φのXGBoostは既存の `n_jobs=4` を使用します。

初回は依存をインストールします。 `uv` が使える場合は `uv venv --seed` で仮想環境とpipを準備し、使えるPython 3.12がなければ専用のPythonも取得します。計算ノードからパッケージを取得できない場合は、取得できるノードで、投入する手法の環境を先に準備してください。

```bash
bash scripts/run_orca_analysis.sh auto --plan
```

`--plan` は環境の準備と実行計画の表示を行います。学習表が未作成の場合は、対象手法の環境で先に02を実行します。既存の `bash scripts/run_orca_autogluon.sh` も利用できます。別のパイプライン設定や手法をジョブごとに指定する場合は `qsub -v SOIL_MODEL=xgboost,SOIL_CONFIG=config/pipeline.autogluon-phi.jsonc go.sh` のように指定できます。

### PyPIへ接続できない場合

Linux x86_64・CPU版PyTorchのAutoGluon環境は、外部接続できるLinux x86_64のPython 3.12端末でwheelを用意し、orcaに転送できます。取得元端末のリポジトリ直下で実行します。

```bash
wheelhouse=.venvs/wheelhouse/autogluon
lock=config/environments/autogluon-linux-x86_64-py312-cpu.txt
mkdir -p "$wheelhouse"
python3.12 -m pip download --only-binary=:all: --no-deps -d "$wheelhouse" \
    -r <(sed '/^torch==/d' "$lock")
python3.12 -m pip download --only-binary=:all: --no-deps -d "$wheelhouse" \
    --index-url https://download.pytorch.org/whl/cpu 'torch==2.7.1+cpu'
scp -r .venvs/wheelhouse matsuda@orca:~/XGB_soil_setting_orca/.venvs/
```

orca上で `git pull --ff-only` を実行し、`bash scripts/run_orca_analysis.sh auto --plan` で環境を準備します。既定のwheelhouseが存在すると、pipを含む依存をそこからだけインストールします。正常に計画が表示されたら `qsub go.sh` で投入できます。仮想環境の作成にはorcaで起動できるPython 3.12が必要です。

APIの対応範囲は [AutoGluon 1.4.0 TabularPredictor.fit](https://auto.gluon.ai/1.4/api/autogluon.tabular.TabularPredictor.fit.html) と [v1.4.0実装](https://github.com/autogluon/autogluon/blob/v1.4.0/tabular/src/autogluon/tabular/predictor/predictor.py) を参照してください。
