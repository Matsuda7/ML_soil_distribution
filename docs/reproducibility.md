# 環境構築・実行の再現手順

GitHubではPythonコード、設定、依存関係、セットアップスクリプト、PBS投入例を管理します。ローカルの絶対パスは環境変数か機械ごとの設定で指定します。

| 保存先 | 扱い |
| --- | --- |
| `config/`、`requirements*.txt`、`scripts/`、`benchmark/` | 手法と実行条件、環境の作り方をGitで管理します。 |
| `data/raw/` | 元データの保管先です。01は指定ソースを取り込み、対応する土質試験XMLを取得できます。別途配布される原本のバージョンやチェックサムは配布元で管理します。 |
| `data/interim/`、`data/cache/`、`data/training/` | 01・02や解析処理で再生成するため、Gitから除外します。 |
| `data/models/` | TabPFNのベースチェックポイントなどを外部から配置します。 |
| `results/`、`logs/`、`metadata/` | 解析結果・実行時記録を保存し、Gitから除外します。ディレクトリの目印と説明書は管理します。 |
| `.venvs/` | `xgboost/`、`tabpfn/`、`autogluon/` を格納します。環境そのものはGitから除外します。 |

## φのAutoGluon解析

Python 3.12を用意し、リポジトリ直下で実行します。既定ではCPU版PyTorchを使います。Linux x86_64・Python 3.12・CPUのAutoGluon環境には検証環境のバージョン表を適用します。

```bash
bash scripts/setup_environment.sh autogluon
.venvs/autogluon/bin/python run_analysis.py --model autogluon --config config/pipeline.autogluon-phi.jsonc --plan
.venvs/autogluon/bin/python 01_collect_data.py --targets phi
.venvs/autogluon/bin/python 02_prepare_data.py --model autogluon --targets phi
.venvs/autogluon/bin/python 03_train_validate.py --model autogluon --targets phi
.venvs/autogluon/bin/python 04_create_distributions.py --model autogluon --targets phi
```

01を実行する前に、ボーリングCSV、DEM、地質シェープファイル一式、J-SHISデータ、格子・マスク、設定した説明変数が必要とする追加原本を置きます。取込元を使う場合は `config/pipeline.jsonc` の `sources` に `{"source": "元データのパス", "destination": "data/raw/配置先"}` を設定します。ディレクトリなら `"directory": true` を加えます。配布元と版をそろえ、`data/raw/collection_manifest.json` のSHA-256で取り込み内容を照合できます。01は配布元が用意する原本そのものを生成する工程ではありません。

XGBoostやTabPFNはセットアップ時の引数を対応する名前に替えます。WSLのWindowsマウント上で展開が遅い場合は、`SOIL_VENV_ROOT` にLinux側のディレクトリを指定し、セットアップが表示したPythonを使います。新しい仮想環境はセットアップから作り直し、既存環境の実体は移動せずに参照できます。

## モジュールの責務

- `config_io.py` はJSON・JSONC、原子的なJSON保存、ファイルのSHA-256を扱います。
- `configuration.py` は保存時の空間条件と推論時の設定を照合します。
- `raster.py` は格子寸法・座標インデックス・マスク・ラスタ保存を扱います。
- `prediction_output.py` は推論バッチとチャンクの出力先を扱います。
- `soil_properties.py` はN値の上下限とφ換算を定義します。

| 実行経路 | 呼び出し先 |
| --- | --- |
| 01〜04の番号付きコマンド | `module/pipeline.py` → 収集・準備・学習・推論。手法の切り替えは `module/backends/`。 |
| `run_analysis.py --stage compare` | `module/experiments/comparison/evaluation.py` → 学習表・空間分割は `data.py`、モデル処理は `models.py`、結果の描画は `reporting.py`、比較用の格子推定は `distribution.py`。 |
| `python -m module.full_distribution` | 比較用パッケージのデータ・モデル・格子処理を再利用する全域分布コマンド。 |

共通の格子計算とバッチ推論は、両経路から参照できる上記の共通モジュールに置きます。

γを実行する場合は、`config/pipeline.jsonc` の対象と工程を設定し、`python run_analysis.py --model xgboost --plan` で確認できます。
