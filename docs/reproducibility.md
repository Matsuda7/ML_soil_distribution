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

今後は01〜04の現行経路と比較実験の依存関係を一覧化し、安定した入口を維持したまま、実験用コードを段階的にサブパッケージへ移せます。前処理や地盤物性の補正を共通化する場合は、対象ごとの欠損・マスク・境界値の仕様をテストで固定してから移すと、旧成果物との互換性を確認しやすくなります。

GitHub側のγの実行条件は `config/pipeline.gamma.jsonc` に保存しています。使う手法を明示して `python run_analysis.py --model xgboost --config config/pipeline.gamma.jsonc --plan` で工程を確認できます。
