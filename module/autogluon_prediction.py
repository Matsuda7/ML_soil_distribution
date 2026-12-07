"""Load a saved AutoGluon fit and stream it through the existing grid builders."""
from pathlib import Path
from shutil import copy2
from uuid import uuid4

import numpy as np
import pandas as pd

from module.autogluon_config import DIRECTORY, load_prediction
from module.autogluon_training import LOGGER, feature_frame, file_log, predictor_class
from module.paths import project_path
from module.prediction_output import predict_in_batches
from module.config_io import read_json, write_json
from module.run_artifacts import archive_grid, training_record

NAME = 'autogluon'


class Model:
    def __init__(self, predictor, name, config, batch_size):
        self.predictor = predictor
        self.name = name
        self.numeric = config['numeric_features']
        self.categorical = config['categorical_features']
        self.batch_size = batch_size

    def predict(self, rows):
        def predict_batch(batch):
            features = feature_frame(batch, self.numeric, self.categorical)
            return self.predictor.predict(features, model=self.name, as_pandas=False)

        return predict_in_batches(predict_batch, rows, self.batch_size)


class IdentityTransform:
    @staticmethod
    def transform(features):
        return features


def selected_models(predictor, selection):
    names = predictor.model_names(can_infer=True)
    best = predictor.model_best
    if selection['mode'] == 'all':
        return [best, *(name for name in names if name != best)]
    name = selection['model_name'] if selection['mode'] == 'specified' else best
    if name not in names:
        raise ValueError(f'Unknown inferable AutoGluon model {name!r}; available: {names}')
    return [name]


def phi_grid(config, model, output, max_chunks):
    from module import phi_prediction
    options = config['prediction_output']
    config = dict(config, model_dir=output.parent / 'model', output_chunk_dir=output / 'chunks',
                  n_value_plot=output / 'N_value_10m.png', phi_plot=output / 'phi_10m.png',
                  phi_text=output / 'phi_10m.txt.gz')
    for key in ('grid_input', 'dem_input', 'dem_cache', 'borehole_data', 'property_mask'):
        config[key] = project_path(config[key])
    phi_prediction.validate_inputs(config, require_xgboost=False)
    rows = phi_prediction.predict_grid(config, max_chunks, False,
                                      assets=(model, IdentityTransform(), config))
    report = dict(status='complete' if rows else 'incomplete', predicted_points=rows)
    if max_chunks is not None:
        report['status'] = 'incomplete'
    if options['save_corrected_predictions'] and report['status'] == 'complete':
        report['phi_points'] = phi_prediction.save_phi_matrix(config['output_chunk_dir'], config['phi_text'], config)
        display = phi_prediction.load_display_points(config['output_chunk_dir'], config['display_spacing_m'])
        phi_prediction.save_plots(display, config)
    if options['save_corrected_predictions'] and not options['save_coordinates']:
        for chunk in config['output_chunk_dir'].glob('N_value_10m_*.csv.gz'):
            table = pd.read_csv(chunk).drop(columns=['x', 'y'])
            temporary = chunk.with_suffix('.gz.tmp')
            table.to_csv(temporary, index=False, compression='gzip')
            temporary.replace(chunk)
    return report


def load_n_artifact(run, config, n_distribution_run):
    from module.c_n_distribution import materialize
    if n_distribution_run:
        return materialize(config['n_distribution'], config, run / 'prediction_n_sources' / uuid4().hex,
                           n_distribution_run)
    return dict(grid=np.load(run / 'n_distribution/n_value.npy', mmap_mode='r'),
                spatial=config['spatial'], metadata=read_json(run / 'n_distribution/source.json'))


def predict_grid(target, config, model, output, max_chunks, n_artifact):
    if target == 'phi':
        return phi_grid(config, model, output, max_chunks)
    if target == 'c':
        from module.c_prediction import predict_grid as predict_c
        return predict_c(config, model, IdentityTransform(), config, output, n_artifact=n_artifact,
                         feature_builder=lambda frame: frame,
                         max_chunks=max_chunks)

    from module.gamma_prediction import predict_grid as predict_gamma
    if not config['create_distribution']:
        return dict(status='complete', distribution='not_requested')
    return predict_gamma(config, {config['gamma_kind']: (model, IdentityTransform(), config)}, output,
                         max_chunks=max_chunks)


def predict_run(target, run, n_distribution_run, max_chunks):
    from module.configuration import saved_prediction_settings
    status, _ = training_record(run, target)
    if (status['status'], status['estimator'], status['target']) != ('trained', NAME, target):
        raise ValueError('A completed AutoGluon stage-03 run is required')
    if not status.get('model_saved'):
        raise ValueError('Stage 03 must use save_model=true for inference')
    options = load_prediction()
    config = saved_prediction_settings(target, run, NAME)
    predictor = predictor_class().load(str(run / 'model'))
    models = selected_models(predictor, options['model_selection'])
    config.update(prediction_output=options['output'], prediction_id=uuid4().hex,
                  plot_model_label='AutoGluon')
    n_artifact = None
    if target == 'c' and 'n_value' in config['numeric_features']:
        n_artifact = load_n_artifact(run, config, n_distribution_run)
        config['n_distribution_source'] = n_artifact['metadata']
    archive_grid(run)
    grid = run / 'grid'
    grid.mkdir()
    products = {name: str(Path('grid') if index == 0 else Path('grid/models') / f'{index:02d}')
                for index, name in enumerate(models)}
    config.update(prediction_models=products)
    write_json(run / 'config.json', config)
    write_json(run / 'run_summary.json', dict(status='predicting', estimator=NAME, output=str(run)))
    results = {}
    try:
        if options['output']['save_config']:
            copy2(DIRECTORY / 'predict.jsonc', grid / 'predict.jsonc')
            write_json(grid / 'resolved_config.json', dict(config, autogluon_predict=options))
        with file_log(grid / 'prediction.log', options['output']['save_prediction_log']):
            inference = options['inference']
            for name, directory in products.items():
                LOGGER.info('Predicting %s with model=%s batch_size=%d', target, name, inference['batch_size'])
                persisted = []
                if inference['persist_models']:
                    persisted = predictor.persist(models=[name], max_memory=inference['max_memory_fraction'])
                    LOGGER.info('Persisted models: %s', persisted)
                model = Model(predictor, name, config, inference['batch_size'])
                # The first model owns the conventional grid layout, with its
                # products moved into place only after the grid builder returns.
                destination = run / directory
                work = run / f'.grid_{config["prediction_id"]}' if destination == grid else destination
                try:
                    results[name] = predict_grid(target, config, model, work, max_chunks, n_artifact)
                    if work != destination and work.exists():
                        for item in work.iterdir():
                            item.rename(destination / item.name)
                        work.rmdir()
                    LOGGER.info('Grid summary for %s: %s', name, results[name])
                except Exception:
                    LOGGER.exception('Prediction failed for %s', name)
                    raise
                finally:
                    if persisted:
                        predictor.unpersist(models=persisted)
        summary = dict(status='complete' if all(r['status'] == 'complete' for r in results.values()) else 'incomplete',
                       estimator=NAME, output=str(run), models=results, model_directories=products,
                       primary_model=models[0], compatible_n_grid=target == 'phi' and
                       options['output']['save_corrected_predictions'] and options['output']['save_coordinates'])
    except Exception as error:
        write_json(run / 'run_summary.json', dict(status='failed', estimator=NAME, output=str(run),
                                                 error=f'{type(error).__name__}: {error}', models=results))
        raise
    write_json(run / 'run_summary.json', summary)
    return summary
