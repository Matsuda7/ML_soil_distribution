"""Handle previous prediction chunks without mixing models or deleting data."""
from pathlib import Path
import tempfile


def prepare_chunk_output(output_dir: Path, resume: bool, policy: str = "error"):
    if policy not in {"archive", "error"}:
        raise ValueError("existing_chunks must be archive or error")
    output_dir.mkdir(parents=True, exist_ok=True)
    if resume or not any(output_dir.glob("N_value_10m_*.csv.gz")):
        return None
    if policy == "error":
        raise FileExistsError(
            f"Prediction chunks already exist under {output_dir}. "
            "Set existing_chunks to archive for fresh predictions. "
            "Use --resume only with the same model, inputs and settings."
        )
    archive = Path(tempfile.mkdtemp(prefix=output_dir.name + "_previous_", dir=output_dir.parent))
    destination = archive / output_dir.name
    output_dir.rename(destination)
    output_dir.mkdir()
    return destination


def predict_in_batches(predict, values, batch_size, *, progress=None, oom_message=None):
    """Evaluate a one-dimensional regressor with bounded batch memory."""
    from time import perf_counter
    import numpy as np

    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('batch_size must be a positive integer')
    batches = []
    for start in range(0, len(values), batch_size):
        batch = values[start:start + batch_size]
        started = perf_counter()
        try:
            predicted = np.asarray(predict(batch), dtype=float)
        except RuntimeError as error:
            if oom_message and 'out of memory' in str(error).lower():
                raise RuntimeError(oom_message) from error
            raise
        if predicted.shape != (len(batch),) or not np.isfinite(predicted).all():
            raise ValueError('Expected one finite prediction per input row')
        batches.append(predicted)
        if progress is not None:
            progress(len(predicted), perf_counter() - started)
    return np.concatenate(batches) if batches else np.empty(0)
