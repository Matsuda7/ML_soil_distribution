"""Compare held-out accuracy with the deployment model's all-observation fit."""
import pandas as pd

from module.xgb_common import regression_metrics


def save_score_plot(held_out, all_observed, rows, path, *, cross_validation):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import MaxNLocator

    def summarize(data, *, complete):
        scores = {}
        for model, group in data.groupby('model', sort=False):
            count = group['row_id'].nunique()
            if count == len(group) and count >= 2 and (not complete or count == rows):
                scores[model] = regression_metrics(group.actual, group.predicted)
        return scores

    test = summarize(held_out, complete=cross_validation)
    overall = summarize(all_observed, complete=True)
    models = sorted(test.keys() | overall.keys(),
                    key=lambda model: test.get(model, {}).get('rmse', float('inf')))
    if not models:
        raise ValueError('No complete model predictions for the evaluation plot')

    fig, axes = plt.subplots(3, 1, figsize=(9.2, max(7.3, len(models) * 1.18)), layout='constrained')
    positions = np.arange(len(models))
    test_label = 'Held-out boreholes (OOF)' if cross_validation else 'Held-out boreholes (test)'
    fig.suptitle(f'Model evaluation · {rows:,} observations\n'
                 'All-observation fit includes training rows', fontsize=14)
    for ax, metric in zip(axes, ('mae', 'rmse', 'r2')):
        for values, offset, color, label in ((test, -.17, '#176782', test_label),
                                              (overall, .17, '#bd6740', 'All observations')):
            results = [values.get(model, {}).get(metric, np.nan) for model in models]
            bars = ax.barh(positions + offset, np.nan_to_num(results), .30, color=color, label=label)
            ax.bar_label(bars, labels=[f'{value:.3f}' if np.isfinite(value) else 'N/A'
                                       for value in results], padding=4, fontsize=8)
        ax.set_yticks(positions, [model.split('__', 1)[0] if model.endswith('_1') else model for model in models])
        ax.invert_yaxis()
        ax.set_title('R²' if metric == 'r2' else metric.upper(), loc='left')
        ax.spines[['top', 'right']].set_visible(False)
        ax.xaxis.set_major_locator(MaxNLocator(6))
        ax.margins(x=.16)
        ax.axvline(0, color='#777777', linewidth=.7)
        ax.grid(axis='x', alpha=.2)
        ax.set_axisbelow(True)
    axes[0].legend(loc='lower center', bbox_to_anchor=(.5, 1), ncol=2, frameon=False, fontsize=9)
    try:
        fig.savefig(path, dpi=180)
    finally:
        plt.close(fig)


def plot_saved_phi_run(run):
    """Render a completed phi run whose evaluation predictions were saved as CSV."""
    held_out = pd.read_csv(run / 'oof_predictions.csv')
    overall = pd.concat([pd.read_csv(run / f'{split}_predictions.csv').query("fold == 'deployment'")
                         for split in ('train', 'validation')], ignore_index=True)
    save_score_plot(held_out, overall, overall.row_id.nunique(),
                    run / 'evaluation_scores.png', cross_validation=True)
