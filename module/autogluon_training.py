"""AutoGluon fits with explicit borehole partitions and independent reporting."""
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version
import logging
import os
import platform
import random
import subprocess
from time import perf_counter

import numpy as np
import pandas as pd

from module.autogluon_config import FIT_SWITCHES
from module.paths import ROOT
from module.soil_properties import N_MIN, N_MAX
from module.xgb_common import regression_metrics

LOGGER = logging.getLogger('autogluon.soil')
SPLITS = ('train', 'validation', 'test')
OBSERVATION_COLUMNS = ('row_id', 'boring_id', 'source_boring_id', 'measurement_no',
                       'record_id', 'sample_id', 'xml_file', 'x', 'y', 'depth')


def predictor_class():
    try:
        from autogluon.tabular import TabularPredictor
    except ImportError as error:
        raise RuntimeError('Install requirements-autogluon.txt in a dedicated Python environment') from error
    if version('autogluon.tabular') != '1.4.0':
        raise RuntimeError('This backend requires autogluon.tabular==1.4.0')
    return TabularPredictor


def feature_frame(data, numeric, categorical):
    features = data[[*numeric, *categorical]].copy()
    for column in numeric:
        features[column] = pd.to_numeric(features[column], errors='coerce').astype(float)
        features[column] = features[column].replace([np.inf, -np.inf], np.nan)
    for column in categorical:
        values = features[column]
        if column in ('jshis_jcode', 'ser'):
            values = pd.to_numeric(values, errors='coerce').astype('Int64')
        features[column] = values.astype('string').astype('category')
    return features


def correct_predictions(values, target):
    if target == 'phi':
        return np.clip(values, N_MIN, N_MAX)
    if target == 'c':
        return np.maximum(values, 0.)
    return values


@contextmanager
def file_log(path, enabled):
    if not enabled:
        yield
        return
    logger = logging.getLogger('autogluon')
    handler = logging.FileHandler(path, encoding='utf-8')
    handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(name)s %(message)s'))
    old_level = logger.level
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    try:
        yield
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)
        handler.close()


def environment():
    packages = {}
    for package in ('autogluon.tabular', 'autogluon.core', 'numpy', 'pandas', 'scipy',
                    'scikit-learn', 'lightgbm', 'catboost', 'xgboost', 'torch', 'fastai',
                    'geopandas', 'shapely', 'pyproj', 'matplotlib'):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
                                         text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT,
                                             text=True, stderr=subprocess.DEVNULL).strip())
    except (OSError, subprocess.SubprocessError):
        commit, dirty = None, None
    try:
        import torch
        gpus = [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]
    except ImportError:
        gpus = None
    cpu = platform.processor()
    if not cpu:
        try:
            from pathlib import Path
            cpu = next((line.partition(':')[2].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                        if line.startswith('model name')), platform.machine())
        except OSError:
            cpu = platform.machine()
    return dict(python=platform.python_version(), platform=platform.platform(), packages=packages,
                git_commit=commit, git_worktree_dirty=dirty, cpu=cpu, logical_cpus=os.cpu_count(), gpus=gpus)


def validate_parts(parts):
    groups = []
    for part in parts:
        if len(part) < 2 or part.boring_id.isna().any():
            raise ValueError('Each AutoGluon partition needs at least two rows with borehole IDs')
        holes = set(part.boring_id)
        if any(holes & previous for previous in groups):
            raise ValueError('Borehole leakage across AutoGluon partitions')
        groups.append(holes)


def fit_partition(predictor_type, path, parts, config, settings, hyperparameters):
    validate_parts(parts)
    label = config['label']
    numeric, categorical = config['numeric_features'], config['categorical_features']
    tables = {}
    for name, part in zip(SPLITS, parts):
        tables[name] = feature_frame(part, numeric, categorical).assign(**{label: part[label].astype(float)})
    seed = settings['random_state']
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        random.seed(seed)
        np.random.seed(seed)
        predictor = predictor_type(label=label, path=str(path), problem_type=settings['problem_type'],
                                   eval_metric=settings['eval_metric'], verbosity=settings['verbosity'])
        predictor.fit(tables['train'], tuning_data=tables['validation'], hyperparameters=hyperparameters,
                      presets=settings['training']['presets'], time_limit=settings['training']['time_limit'],
                      **settings['resources'], **FIT_SWITCHES)
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
    return predictor, tables


def record_status(predictor, candidates, fold):
    successful = predictor.model_names()
    failure_table = predictor.model_failures()
    failures = {row.model: f'{row.exc_type}: {row.exc_str}' for row in failure_table.itertuples()}
    records = []
    for family, suffix in candidates:
        model = next((name for name in successful if suffix and name.endswith(suffix)), None)
        failure = next((name for name in failures if suffix and name.endswith(suffix)), None)
        if model:
            status, reason = 'success', ''
        elif failure:
            status, reason = 'failed', failures[failure]
        elif suffix is None:
            status, reason = 'skipped', 'disabled in configuration'
        else:
            status, reason = 'skipped', 'AutoGluon did not fit this candidate (see training log)'
        records.append(dict(fold=fold, family=family, variant=suffix, model=model or failure,
                            status=status, reason=reason))
    return records


def score_table(table, split, fit_seconds, metrics):
    values = regression_metrics(table.actual, table.predicted)
    return dict(model=table.model.iloc[0], fold=table.fold.iloc[0], split=split, rows=len(table),
                fit_seconds=fit_seconds, **{metric: values[metric.lower()] for metric in metrics})


def evaluate_partition(predictor, tables, parts, config, settings, leaderboard, fold):
    evaluation, output = settings['evaluation'], settings['output']
    models = predictor.model_names() if evaluation['evaluate_all_models'] else [predictor.model_best]
    fit_times = leaderboard.set_index('model')['fit_time'].to_dict()
    scores, predictions, importance = [], {}, []
    target, label = config['target'], config['label']
    for model in models:
        for split, part in zip(SPLITS, parts):
            if split == 'train' and not evaluation['evaluate_training_data']:
                continue
            if split == 'test' and not evaluation['evaluate_test_data']:
                continue
            started = perf_counter()
            values = predictor.predict(tables[split].drop(columns=label), model=model, as_pandas=False)
            if not np.isfinite(values).all():
                raise ValueError(f'Non-finite predictions from {model} on {split}')
            table = part.filter(items=OBSERVATION_COLUMNS).assign(
                fold=fold, model=model, actual=part[label], raw_prediction=values,
                predicted=correct_predictions(values, target))
            table['residual'] = table.actual - table.predicted
            scores.append(dict(score_table(table, split, fit_times[model], evaluation['metrics']),
                               prediction_seconds=perf_counter() - started))
            predictions.setdefault(split, []).append(table)
        if output['save_feature_importance']:
            conditions = dict(feature_stage='original', subsample_size=5000, num_shuffle_sets=5)
            result = predictor.feature_importance(tables['validation'], model=model, silent=True,
                                                  **conditions).rename_axis('feature').reset_index()
            importance.append(result.assign(model=model, fold=fold, split='validation',
                                            source_rows=len(tables['validation']),
                                            eval_metric=settings['eval_metric'], **conditions))
    return scores, predictions, importance
