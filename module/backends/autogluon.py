"""AutoGluon hooks for the existing stage-02 tables and stage-03/04 workflow."""
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

from module.autogluon_config import DIRECTORY, FIT_SWITCHES, load_training
from module.paths import XGBOOST_TRAINING, project_path
from module.config_io import read_json, write_json

NAME = 'autogluon'


def prepare(targets):
    from module.backends.xgboost import prepare as prepare_shared_tables
    return prepare_shared_tables(targets)


def check_preparation(path, signature):
    stored = read_json(path.parent / 'preparation_summary.json')['signature']
    # Only the training depth bounds affect row selection in these stage-02 tables.
    for settings in (stored, signature):
        depth = settings['training_depth']
        settings['training_depth'] = {key: depth.get(key) for key in
                                      ('training_min_depth_m', 'training_max_depth_m')}
        if 'n_comparison' in settings and settings['n_comparison'].get('enabled') is False:
            settings['n_comparison'] = {'enabled': False}
    if stored != signature:
        raise ValueError(f'Prepared table settings differ from current settings: {path}. Run stage 02.')


def load_data(target, gamma_kind):
    import pandas as pd
    from module.config_snapshot import SPATIAL_KEYS
    from module.configuration import load_model_settings
    from module.xgb_common import load_model_config
    if target == 'phi':
        from module import phi_prediction, phi_training
        from module.configuration import load_prediction_settings
        config = load_prediction_settings(phi_prediction.DEFAULT_CONFIG)
        config['spatial'] = {key: config[key] for key in SPATIAL_KEYS}
        config['validation'] = phi_training.load_validation_config()
        config['model_settings'] = settings = load_model_settings()
        numeric, categorical = load_model_config(phi_training.MODEL_CONFIG)
        path, label = phi_training.INPUT_CSV, phi_training.TARGET_COLUMN
        data = phi_training.load_dataset(path, numeric, categorical, settings['training_max_depth_m'],
                                         settings['training_min_depth_m'], settings['include_n50'])
        config.update(model_config=str(phi_training.MODEL_CONFIG),
                      numeric_features=numeric, categorical_features=categorical,
                      training_depth_filter=data.attrs['training_depth_filter'],
                      training_n_filter=data.attrs['training_n_filter'])
    else:
        label = 'target'
        if target == 'c':
            from module.c_model_a import load_config, signature
            config = load_config()
            path = XGBOOST_TRAINING / 'c/model_A/model_dataset.csv'
        elif target == 'gamma':
            from module.gamma_config import load_config, data_signature as signature
            config = load_config()
            config['gamma_kind'] = gamma_kind or config['gamma_kind']
            if config['distribution_model'] != 'no_n':
                raise ValueError('AutoGluon gamma supports distribution_model=no_n')
            path = XGBOOST_TRAINING / 'gamma' / f"{config['gamma_kind']}.csv"
        else:
            raise ValueError(f'Unsupported AutoGluon target: {target}')
        check_preparation(path, signature(config))
        data = pd.read_csv(path)
    config.update(estimator=NAME, target=target, label=label, training_dataset=str(path))
    return data, config


def split_plan(data, config):
    from sklearn.model_selection import GroupShuffleSplit
    from module.phi_training import borehole_cv_parts
    from module.validation import split_data
    validation = config['validation']
    if validation['mode'] != 'borehole':
        raise ValueError('AutoGluon requires validation.mode=borehole')
    if config['target'] == 'phi':
        for fold, _, train, tuning, test in borehole_cv_parts(data, validation):
            yield f'fold_{fold}', (train, tuning, test)
        splitter = GroupShuffleSplit(n_splits=1, test_size=validation['validation_size'],
                                     random_state=validation['random_state'])
        train, tuning = next(splitter.split(data, groups=data.boring_id))
        yield 'deployment', (data.iloc[train], data.iloc[tuning])
    else:
        yield 'holdout', split_data(data, validation, target_column=config['label'])


def train_models(run, model_root, data, config, settings, hyperparameters, candidates, predictor_type):
    import numpy as np
    import pandas as pd
    from module.autogluon_training import (LOGGER, OBSERVATION_COLUMNS, SPLITS, evaluate_partition,
                                           fit_partition, record_status, score_table, validate_parts)
    output = settings['output']
    data = data.reset_index(drop=True).assign(row_id=lambda frame: np.arange(len(frame)))
    predictors = set(config['numeric_features']) | set(config['categorical_features'])
    if predictors & {'boring_id', 'source_boring_id', '_validation_group', 'row_id', config['label']}:
        raise ValueError('Group IDs, observation IDs and target must be excluded from the features')
    if not np.isfinite(data[config['label']]).all() or not np.isfinite(data.depth).all():
        raise ValueError('AutoGluon requires finite target and depth values')
    if (config['target'] == 'gamma' and (data[config['label']] <= 0).any()
            or config['target'] == 'c' and (data[config['label']] < 0).any()):
        raise ValueError('Invalid target values in the prepared learning table')

    memberships, statuses, leaderboards, scores, importance = [], [], [], [], []
    predictions = {}
    plan = list(split_plan(data, config))
    for _, parts in plan:
        validate_parts(parts)
    for fold, parts in plan:
        is_deployment = fold in ('deployment', 'holdout')
        if fold == 'deployment' and not (output['save_model'] or output.get('save_score_plot', True)):
            continue
        path = model_root / ('model' if is_deployment else f'evaluation/{fold}/model')
        memberships.extend(part.filter(items=OBSERVATION_COLUMNS).assign(fold=fold, split=split)
                           for split, part in zip(SPLITS, parts))
        pd.concat(memberships, ignore_index=True).to_csv(run / 'split_assignments.csv', index=False)
        LOGGER.info('Fitting %s with %s rows per partition', fold, [len(part) for part in parts])
        try:
            predictor, tables = fit_partition(predictor_type, path, parts, config, settings, hyperparameters)
        except Exception as error:
            LOGGER.exception('AutoGluon could not complete fit for %s', fold)
            statuses.extend(dict(fold=fold, family=family, variant=suffix, model=None, status='skipped',
                                 reason=f'fit aborted: {type(error).__name__}: {error}' if suffix else
                                 'disabled in configuration') for family, suffix in candidates)
            pd.DataFrame(statuses).to_csv(run / 'model_status.csv', index=False)
            raise
        statuses.extend(record_status(predictor, candidates, fold))
        pd.DataFrame(statuses).to_csv(run / 'model_status.csv', index=False)
        if not predictor.model_names():
            raise RuntimeError(f'No models trained in {fold}; see model_status.csv')
        leader = predictor.leaderboard()
        if (leader['stack_level'] != 1).any() or leader['model'].str.startswith('WeightedEnsemble').any():
            raise RuntimeError('Unexpected AutoGluon ensemble or stack model')
        leaderboards.append(leader.assign(fold=fold, score_split='validation',
                                          eval_metric=settings['eval_metric']))
        if is_deployment:
            config['best_model'] = predictor.model_best
            config['successful_models'] = predictor.model_names()
            config['training_depth_range_m'] = [float(parts[0].depth.min()), float(parts[0].depth.max())]
        fold_scores, fold_predictions, fold_importance = evaluate_partition(
            predictor, tables, parts, config, settings, leader, fold)
        scores.extend(fold_scores)
        importance.extend(fold_importance)
        for split, tables in fold_predictions.items():
            predictions.setdefault(split, []).extend(tables)

    if output.get('save_score_plot', True):
        from module.autogluon_reporting import save_score_plot
        cv = config['target'] == 'phi'
        deployment_fold = 'deployment' if cv else 'holdout'
        held_out = pd.concat(predictions['test'], ignore_index=True)
        all_observed = pd.concat([table for tables in predictions.values() for table in tables
                                  if table.fold.iloc[0] == deployment_fold], ignore_index=True)
        save_score_plot(held_out, all_observed, len(data), run / 'evaluation_scores.png',
                        cross_validation=cv)
    if output['save_leaderboard']:
        pd.concat(leaderboards, ignore_index=True).to_csv(run / 'leaderboard.csv', index=False)
    if output['save_metrics']:
        table = pd.DataFrame(scores)
        if config['target'] == 'phi':
            table[table.fold.str.startswith('fold_')].to_csv(run / 'fold_metrics.csv', index=False)
            if 'test' in predictions:
                oof = pd.concat(predictions['test'], ignore_index=True)
                for model, rows in oof.groupby('model'):
                    fit_seconds = table.loc[(table.model == model) & (table.split == 'test'), 'fit_seconds'].sum()
                    scores.append(dict(score_table(rows.assign(fold='oof'), 'test', fit_seconds,
                                                   settings['evaluation']['metrics']),
                                       coverage=rows.row_id.nunique()/len(data)))
                table = pd.DataFrame(scores)
        table.to_csv(run / 'metrics.csv', index=False)
    if output['save_predictions']:
        for split, tables in predictions.items():
            table = pd.concat(tables, ignore_index=True)
            table.to_csv(run / f'{split}_predictions.csv', index=False)
            if config['target'] == 'phi' and split == 'test':
                table.sort_values(['model', 'row_id']).to_csv(run / 'oof_predictions.csv', index=False)
    if importance:
        pd.concat(importance, ignore_index=True).to_csv(run / 'feature_importance.csv', index=False)


def train(target, gamma_kind=None, n_distribution_run=None, prepared_data=None):
    from module.autogluon_training import environment, file_log, predictor_class
    from module.output_layout import create_target_directory
    settings, ensemble, hyperparameters, candidates = load_training()
    predictor_type = predictor_class()
    data, config = load_data(target, gamma_kind)
    run_name = f"gamma_{config['gamma_kind']}" if target == 'gamma' else target
    run = create_target_directory(run_name)
    output = settings['output']
    config.update(output_dir=str(run), autogluon_train=settings, evaluation_config=ensemble,
                  autogluon_fit={**FIT_SWITCHES, 'hyperparameters': hyperparameters})
    status = dict(status='training', target=target, estimator=NAME, output=str(run),
                  gamma_kind=config.get('gamma_kind'), model_saved=output['save_model'])
    write_json(run / 'training_status.json', status)
    write_json(run / 'run_summary.json', status)
    try:
        write_json(run / 'environment.json', environment())
        if output['save_config']:
            for name in ('train.jsonc', 'model_ensemble.jsonc'):
                copy2(DIRECTORY / name, run / name)
            copy2(project_path(config.get('model_config', f'config/{target}/features.jsonc')),
                  run / 'features.jsonc')
            write_json(run / 'resolved_config.json', config)
        if target == 'c' and 'n_value' in config['numeric_features']:
            from module.c_n_distribution import attach, materialize
            artifact = materialize(config['n_distribution'], config, run / 'n_distribution', n_distribution_run)
            data = attach(data, artifact)
            config['n_distribution_source'] = artifact['metadata']
            config['evaluation_scope'] = 'conditional_on_saved_n_grid; upstream holdout independence unverified'
        with file_log(run / 'training.log', output['save_training_log']):
            if output['save_model']:
                train_models(run, run, data, config, settings, hyperparameters, candidates, predictor_type)
            else:
                with TemporaryDirectory(dir=run) as temporary:
                    train_models(run, Path(temporary), data, config, settings, hyperparameters,
                                 candidates, predictor_type)
        if output['save_model']:
            write_json(run / 'training_config.json', config)
            write_json(run / 'config.json', config)
        if output['save_config']:
            write_json(run / 'resolved_config.json', config)
        status['status'] = 'trained'
    except Exception as error:
        status.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        write_json(run / 'training_status.json', status)
        write_json(run / 'run_summary.json', status)
    return status


def predict(target, run, n_distribution_run=None, max_chunks=None):
    from module.autogluon_prediction import predict_run
    return predict_run(target, project_path(run), n_distribution_run, max_chunks)
