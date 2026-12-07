"""Load shared and target-specific model/prediction settings."""
import math
from module.config_io import load_jsonc_config, read_json
from module.paths import project_path


def model_settings_path():
    path = project_path("config/model.jsonc")
    return path if path.is_file() else project_path("config/model.json")


def _read_json(path):
    if path == "config/model.json":
        path = model_settings_path()
    path = project_path(path)
    return load_jsonc_config(path) if path.suffix == ".jsonc" else read_json(path)


def load_model_settings(path="config/model.json"):
    """Read the common inclusive training-depth range and N=50 policy."""
    settings = _read_json(path)
    minimum = settings.get("training_min_depth_m")
    maximum = settings.get("training_max_depth_m")
    for name, value in (("training_min_depth_m", minimum), ("training_max_depth_m", maximum)):
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                  or not math.isfinite(value) or value < 0):
            raise ValueError(f"{name} must be null or a finite non-negative number")
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError("training_min_depth_m must not exceed training_max_depth_m")
    if not isinstance(settings.get("include_n50", True), bool):
        raise ValueError("include_n50 must be true or false")
    settings.setdefault("include_n50", True)
    return settings


def load_prediction_settings(path):
    """Merge shared spatial/validation settings and target-specific options."""
    target = _read_json(path)
    spatial_path = target.get("spatial_config", "config/spatial.json")
    config = {**_read_json(spatial_path), **target, "spatial_config": spatial_path}
    validation_path = target.get("validation_config", "config/validation.json")
    config["validation_config"] = validation_path
    config["validation"] = {**_read_json(validation_path), **target.get("validation", {})}
    model = _read_json("config/model.json")
    for key in ("prediction_depth_m", "observed_depth_tolerance_m"):
        value = model.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and non-negative in the model settings")
        config[key] = value
    return config


def saved_prediction_settings(target, run, estimator):
    from module.config_io import read_json
    saved = read_json(run/('training_config.json' if (run/'training_config.json').is_file() else 'config.json'))
    if saved.get('estimator','xgboost') != estimator:
        raise ValueError('Saved model belongs to a different estimator')
    current = load_prediction_settings(f'config/{target}/prediction.json')
    spatial = saved.get('spatial',saved)
    for key in ('grid_crs','grid_spacing_m','property_mask_bounds'):
        if spatial[key] != current[key]:
            raise ValueError(f'Prediction {key} differs from saved training context; train with the intended spatial settings')
    for key in ('grid_input','dem_input','property_mask'):
        if project_path(spatial[key]).resolve() != project_path(current[key]).resolve():
            raise ValueError(f'Prediction {key} differs from saved training context')
    size = current.get('input_chunk_size')
    if type(size) is not int or size < 1:
        raise ValueError('input_chunk_size must be a positive integer')
    ratio = current['display_spacing_m']/float(current['grid_spacing_m'])
    if not math.isfinite(ratio) or ratio < 1 or not math.isclose(ratio,round(ratio)):
        raise ValueError('display_spacing_m must be a positive multiple of grid spacing')
    # Feature/soil/model settings come from training. Only explicit prediction knobs can change.
    for key in ('prediction_depth_m','observed_depth_tolerance_m','input_chunk_size','display_spacing_m',
                'write_text_matrix','create_distribution','n_plot_min','n_plot_max',
                'include_outside_dem_boreholes','outside_dem_fill_value','existing_chunks'):
        if key in current: saved[key] = current[key]
    saved['output_dir'] = str(run)
    return saved
