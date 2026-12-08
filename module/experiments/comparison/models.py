"""XGBoost estimator construction and bounded-memory prediction batches."""
import numpy as np
from module.prediction_output import predict_in_batches
from module.xgb_common import build_regressor


def dense(values):
    return np.asarray(values.toarray() if hasattr(values, 'toarray') else values, dtype=np.float32)


def build_model(name, config, rows, columns):
    if name != 'xgboost':
        raise ValueError('Only xgboost is supported')
    params = dict(config['xgboost'])
    if 'early_stopping_rounds' in params or 'callbacks' in params:
        raise ValueError('Spatial evaluation uses fixed parameters; no outer-fold tuning')
    params['random_state'] = config['random_state']
    return build_regressor(params)


def predict_batches(model, values, batch_size):
    return predict_in_batches(model.predict, values, batch_size)


def save_model(model, name, directory):
    if name != 'xgboost':
        raise ValueError('Only xgboost is supported')
    model.save_model(directory / 'model.json')
