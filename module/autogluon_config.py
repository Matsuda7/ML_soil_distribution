"""Read and validate the optional AutoGluon backend configuration."""
import math

from module.config_io import load_jsonc_config
from module.paths import CONFIG

DIRECTORY = CONFIG / 'AutoGluon'
FAMILIES = ('GBM', 'CAT', 'XGB', 'RF', 'XT', 'KNN', 'NN_TORCH', 'FASTAI')
METRICS = ('R2', 'RMSE', 'MAE')
FIT_SWITCHES = dict(
    num_bag_folds=0, num_bag_sets=1, num_stack_levels=0,
    auto_stack=False, dynamic_stacking=False, fit_weighted_ensemble=False,
    hyperparameter_tune_kwargs=None, refit_full=False, set_best_to_refit_full=False,
    keep_only_best=False, raise_on_no_models_fitted=False,
)


def require(condition, message):
    if not condition:
        raise ValueError(f'AutoGluon: {message}')


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def booleans(section, names):
    for key in names.split():
        require(type(section[key]) is bool, f'{key} must be true or false')


def load_training(directory=DIRECTORY):
    train = load_jsonc_config(directory / 'train.jsonc')
    ensemble = load_jsonc_config(directory / 'model_ensemble.jsonc')
    training, resources, evaluation = (train[key] for key in ('training', 'resources', 'evaluation'))
    require(train['problem_type'] == 'regression', 'problem_type must be regression')
    require(train['eval_metric'] in ('root_mean_squared_error', 'mean_absolute_error', 'r2'),
            'unsupported eval_metric')
    seed = train['random_state']
    require(type(seed) is int and 0 <= seed < 2**32, 'random_state must be an integer in [0, 2^32)')
    require(type(train['verbosity']) is int and 0 <= train['verbosity'] <= 4, 'verbosity must be 0–4')
    require(training['presets'] == 'medium_quality', 'only the medium_quality preset is supported')
    require(training['time_limit'] is None or positive(training['time_limit']), 'invalid time_limit')
    for key, minimum in [('num_cpus', 1), ('num_gpus', 0)]:
        value = resources[key]
        require(value == 'auto' or (type(value) is int and value >= minimum), f'invalid {key}')
    require(resources['memory_limit'] == 'auto' or positive(resources['memory_limit']), 'invalid memory_limit')
    require(resources['fit_strategy'] == 'sequential', 'only sequential fit is supported')
    metrics = evaluation['metrics']
    require(isinstance(metrics, list) and metrics and all(item in METRICS for item in metrics),
            'metrics must be a nonempty list of R2, RMSE, MAE')
    booleans(evaluation, 'evaluate_all_models evaluate_training_data evaluate_test_data')
    booleans(train['output'], 'save_model save_leaderboard save_metrics save_predictions '
             'save_feature_importance save_training_log save_config')

    output = train['output']
    output.setdefault('save_score_plot', True)
    booleans(output, 'save_score_plot')
    if output['save_score_plot']:
        require(evaluation['evaluate_training_data'] and evaluation['evaluate_test_data'],
                'save_score_plot requires training and test evaluation')

    fixed = [
        (training, dict(refit_full=False, set_best_to_refit_full=False)),
        (ensemble['bagging'], dict(enabled=False, num_bag_folds=0, num_bag_sets=1, save_bag_folds=True)),
        (ensemble['stacking'], dict(enabled=False, auto_stack=False, num_stack_levels=0, dynamic_stacking=False)),
        (ensemble['weighted_ensemble'], dict(enabled=False)),
        (ensemble['hyperparameter_tuning'], dict(enabled=False)),
    ]
    for section, values in fixed:
        for key, value in values.items():
            require(type(section[key]) is type(value) and section[key] == value,
                    f'{key}={section[key]!r} is unsupported in this release')

    hyperparameters, candidates = {}, []
    for family, model in ensemble['models'].items():
        require(family in FAMILIES, f'unknown model family {family}')
        booleans(model, 'enabled')
        variants = model['hyperparameters']
        variants = [variants] if isinstance(variants, dict) else variants
        require(isinstance(variants, list) and variants and all(isinstance(v, dict) for v in variants),
                f'{family}.hyperparameters must be an object or nonempty object list')
        if not model['enabled']:
            candidates.append((family, None))
            continue
        hyperparameters[family] = []
        for index, params in enumerate(variants, 1):
            args = params.get('ag_args', {})
            fit_args = params.get('ag_args_fit', {})
            require(isinstance(args, dict) and isinstance(fit_args, dict), f'invalid {family} ag_args')
            require(not (set(args) & {'model_type', 'name', 'name_prefix', 'name_suffix', 'name_main'}
                         or 'hyperparameter_tune_kwargs' in fit_args or 'ag_args_ensemble' in params),
                    f'{family} cannot override model identity, ensemble or tuning settings')
            suffix = f'__{family}_{index}'
            candidates.append((family, suffix))
            hyperparameters[family].append({**params, 'ag_args': {**args, 'name_suffix': suffix}})
    require(bool(hyperparameters), 'enable at least one model')
    return train, ensemble, hyperparameters, candidates


def load_prediction(directory=DIRECTORY):
    options = load_jsonc_config(directory / 'predict.jsonc')
    selection, inference, output = (options[key] for key in ('model_selection', 'inference', 'output'))
    mode, name = selection['mode'], selection['model_name']
    require(mode in ('best', 'specified', 'all'), 'mode must be best, specified or all')
    require(isinstance(name, str) and bool(name.strip()) if mode == 'specified' else name is None,
            'model_name is required for specified and must be null otherwise')
    size = inference['batch_size']
    require(type(size) is int and size > 0, 'batch_size must be a positive integer')
    booleans(inference, 'persist_models')
    fraction = inference['max_memory_fraction']
    require(positive(fraction) and fraction <= 1, 'max_memory_fraction must be in (0, 1]')
    booleans(output, 'save_coordinates save_depth save_raw_predictions save_corrected_predictions '
             'save_prediction_log save_config')
    require(output['save_raw_predictions'] or output['save_corrected_predictions'],
            'enable raw or corrected prediction output')
    return options
