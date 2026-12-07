"""Borehole isolation and optional real AutoGluon stage-03/04 smoke tests."""
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np
import pandas as pd

from module.autogluon_config import DIRECTORY, FIT_SWITCHES, load_prediction, load_training
from module.backends import autogluon
from module.output_layout import output_session
from module.validation import load_config


def observations():
    return pd.DataFrame({
        'boring_id': np.repeat([f'H{i:02}' for i in range(20)], 4),
        'measurement_no': np.tile(np.arange(4), 20),
        'x': np.repeat(np.arange(20), 4).astype(float),
        'y': 0.,
        'depth': np.tile(np.arange(1, 5), 20).astype(float),
        'n_value': np.arange(80) % 43 + 2.,
        'symbol': np.tile(['sand', 'clay', None, 'sand'], 20),
    })


class AutoGluonConfigTests(unittest.TestCase):
    def test_config_defaults_and_unsupported_switches(self):
        _, ensemble, params, _ = load_training()
        self.assertEqual(set(params), set(ensemble['models']) - {'FASTAI'})
        self.assertEqual(load_prediction()['model_selection']['mode'], 'best')
        self.assertEqual(FIT_SWITCHES['num_bag_folds'], 0)
        self.assertEqual(FIT_SWITCHES['num_stack_levels'], 0)
        self.assertIsNone(FIT_SWITCHES['hyperparameter_tune_kwargs'])
        self.assertFalse(FIT_SWITCHES['fit_weighted_ensemble'])
        for feature in ('bagging', 'stacking', 'weighted_ensemble', 'hyperparameter_tuning'):
            current = json.loads(json.dumps(ensemble))
            current[feature]['enabled'] = True
            with self.subTest(feature=feature), TemporaryDirectory() as tmp:
                directory = Path(tmp)
                (directory / 'train.jsonc').write_bytes((DIRECTORY / 'train.jsonc').read_bytes())
                (directory / 'model_ensemble.jsonc').write_text(json.dumps(current))
                with self.assertRaisesRegex(ValueError, 'unsupported'):
                    load_training(directory)

    def test_borehole_partitions(self):
        data = observations()
        plan = list(autogluon.split_plan(data, dict(target='phi', validation=load_config())))
        test_rows = []
        for name, parts in plan:
            membership = pd.concat([part.assign(split=i) for i, part in enumerate(parts)])
            self.assertTrue(membership.groupby('boring_id').split.nunique().eq(1).all())
            if name.startswith('fold_'):
                test_rows.extend(parts[2].index)
        self.assertEqual(sorted(test_rows), list(data.index))


try:
    HAS_AUTOGLUON = importlib.util.find_spec('autogluon.tabular') is not None
except ModuleNotFoundError:
    HAS_AUTOGLUON = False


@unittest.skipUnless(HAS_AUTOGLUON, 'install requirements-autogluon.txt for the real training smoke test')
class AutoGluonIntegrationTests(unittest.TestCase):
    def test_train_reload_and_render_phi(self):
        from module import phi_prediction
        from module.autogluon_prediction import Model, selected_models
        from module.autogluon_training import predictor_class
        from module.config_snapshot import SPATIAL_KEYS

        with TemporaryDirectory() as tmp, output_session(Path(tmp)), ExitStack() as patches:
            directory = Path(tmp)
            (directory / 'train.jsonc').write_bytes((DIRECTORY / 'train.jsonc').read_bytes())
            settings, ensemble, _, _ = load_training()
            settings['verbosity'] = 1
            settings['output'].update(save_metrics=True, save_predictions=True)
            settings['resources']['num_cpus'] = 1
            ensemble['models'] = {family: dict(enabled=family in ('RF', 'XT'), hyperparameters={})
                                  for family in ensemble['models']}
            ensemble['models']['RF']['hyperparameters'] = [{'n_estimators': 8}, {'n_estimators': 12}]
            ensemble['models']['XT']['hyperparameters'] = {'n_estimators': 8}
            (directory / 'train.jsonc').write_text(json.dumps(settings))
            (directory / 'model_ensemble.jsonc').write_text(json.dumps(ensemble))
            train_settings = load_training(directory)
            grid_input = directory / 'grid.txt'
            grid_input.write_text('0 0 10 0\n10 0 10 0\n0 10 10 0\n10 10 10 0\n')
            mask = directory / 'mask.txt'
            mask.write_text('1 1\n1 0\n')
            data_path = directory / 'spt.csv'
            data_path.write_text('jshis_meshcode\n123456789\n')
            config = dict(grid_input=grid_input, dem_input=grid_input, dem_cache=directory / 'dem.npy',
                          borehole_data=grid_input, property_mask=mask, grid_crs='EPSG:6675',
                          grid_spacing_m=10., property_mask_spacing_m=10.,
                          property_mask_bounds=dict(xmin=0., xmax=10., ymin=0., ymax=10.),
                          prediction_depth_m=5., display_spacing_m=10., input_chunk_size=2,
                          n_plot_min=0., n_plot_max=50., numeric_features=['x', 'depth'],
                          categorical_features=['symbol'], training_dataset=str(data_path),
                          target='phi', label='n_value', validation=load_config(), estimator='autogluon')
            config['spatial'] = {key: config[key] for key in SPATIAL_KEYS}
            data = observations()
            patches.enter_context(patch.object(autogluon, 'load_training', return_value=train_settings))
            patches.enter_context(patch.object(autogluon, 'load_data', return_value=(data, config)))
            patches.enter_context(patch.object(autogluon, 'DIRECTORY', directory))
            trained = autogluon.train('phi')
            run = Path(trained['output'])
            predictor = predictor_class().load(str(run / 'model'))
            names = predictor.model_names()
            self.assertEqual(len(names), 3)
            self.assertTrue(all(name.endswith(('__RF_1', '__RF_2', '__XT_1')) for name in names))
            self.assertTrue(predictor.leaderboard()['stack_level'].eq(1).all())
            self.assertEqual(selected_models(predictor, {'mode': 'best'}), [predictor.model_best])
            self.assertEqual(set(selected_models(predictor, {'mode': 'all'})), set(names))
            with self.assertRaisesRegex(ValueError, 'Unknown'):
                selected_models(predictor, {'mode': 'specified', 'model_name': 'missing'})
            model = Model(predictor, names[-1], config, batch_size=2)
            self.assertEqual(len(model.predict(data.head(5))), 5)

            oof = pd.read_csv(run / 'oof_predictions.csv')
            self.assertEqual(len(oof), len(data) * len(names))
            self.assertFalse(oof.duplicated(['row_id', 'model']).any())
            self.assertEqual(len(pd.read_csv(run / 'feature_importance.csv').model.unique()), 3)
            self.assertTrue(pd.read_csv(run / 'model_status.csv').query('family == "FASTAI"').status.eq('skipped').all())
            self.assertTrue((run / 'evaluation/fold_1/model/predictor.pkl').is_file())
            for filename in ('metrics.csv', 'leaderboard.csv', 'fold_metrics.csv', 'split_assignments.csv',
                             'train_predictions.csv', 'validation_predictions.csv', 'test_predictions.csv',
                             'environment.json', 'resolved_config.json', 'training.log', 'evaluation_scores.png'):
                self.assertTrue((run / filename).is_file(), filename)

            # Keep the legacy matrix/mask/plot functions active. Substitute the
            # external geological datasets and observation overlay for this 2×2 fixture.
            patches.enter_context(patch('module.configuration.saved_prediction_settings', return_value=config))
            patches.enter_context(patch.object(phi_prediction, 'MODEL_DATASET', data_path))
            for helper in ('load_geology', 'load_regional_jshis', 'load_or_create_dem_cache'):
                patches.enter_context(patch.object(phi_prediction, helper, return_value=None))
            patches.enter_context(patch.object(phi_prediction, 'sample_terrain_features',
                                                side_effect=lambda frame, *a, **kw:
                                                np.tile([10., 0., 0., 0.], (len(frame), 1))))
            patches.enter_context(patch.object(phi_prediction, 'attach_spatial_attributes',
                                                side_effect=lambda frame, *args: frame.assign(symbol='sand')))
            patches.enter_context(patch('module.observed_overlay.add_overlay', return_value=[]))
            options = load_prediction()
            options['model_selection'] = dict(mode='specified', model_name=names[-1])
            options['inference']['batch_size'] = 1
            patches.enter_context(patch('module.autogluon_prediction.load_prediction', return_value=options))
            result = autogluon.predict('phi', run)
            self.assertEqual(result['status'], 'complete')
            self.assertEqual(result['primary_model'], names[-1])
            self.assertTrue((run / 'grid/phi_10m.png').is_file())
            self.assertTrue((run / 'grid/phi_10m.txt.gz').is_file())
            points = phi_prediction.load_display_points(run / 'grid/chunks', 10.)
            self.assertEqual(len(phi_prediction.apply_property_mask_to_points(points, config)), 3)
            np.testing.assert_allclose(
                points.predicted_n_value,
                model.predict(points.assign(depth=5., symbol='sand')),
                rtol=1e-6)
            options['model_selection'] = dict(mode='all', model_name=None)
            options['output'].update(save_corrected_predictions=False, save_coordinates=False,
                                     save_depth=False)
            result = autogluon.predict('phi', run)
            self.assertEqual(set(result['model_directories']), set(names))
            for path in result['model_directories'].values():
                output = run / path
                chunk = next((output / 'chunks').glob('*.csv.gz'))
                self.assertEqual(pd.read_csv(chunk).columns.tolist(), ['predicted_n_raw'])
                self.assertFalse((output / 'phi_10m.png').exists())
