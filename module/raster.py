"""Shared full-resolution prop masks and zero/nonzero boundaries."""
import gzip
import math
from pathlib import Path
import contourpy
import numpy as np

def grid_shape(spatial):
    bounds = spatial['property_mask_bounds']
    spacing = float(spatial['grid_spacing_m'])
    if not math.isfinite(spacing) or spacing <= 0 or spacing != float(spatial['property_mask_spacing_m']):
        raise ValueError('Gamma grid and prop spacing must be the same positive value')
    sizes = [(float(bounds[hi])-float(bounds[lo]))/spacing for lo,hi in [('ymin','ymax'),('xmin','xmax')]]
    if any(not math.isfinite(n) or n < 1 or not math.isclose(n, round(n), abs_tol=1e-7) for n in sizes):
        raise ValueError('Invalid gamma grid bounds')
    return tuple(int(round(n))+1 for n in sizes)


def grid_indices(points,spatial,shape):
    b=spatial['property_mask_bounds'];step=float(spatial['grid_spacing_m'])
    x=points.x.to_numpy(dtype=float);y=points.y.to_numpy(dtype=float)
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError('Non-finite prediction coordinates')
    xi=np.rint((x-b['xmin'])/step).astype(np.int64);yi=np.rint((y-b['ymin'])/step).astype(np.int64)
    inside=(xi>=0)&(xi<shape[1])&(yi>=0)&(yi<shape[0])
    aligned=np.isclose(x,b['xmin']+xi*step,rtol=0,atol=1e-4)&np.isclose(y,b['ymin']+yi*step,rtol=0,atol=1e-4)
    if np.any(inside & ~aligned):
        raise ValueError('Prediction grid is not aligned with configured prop/DEM spacing')
    return xi,yi,inside


def read_binary_mask(path, shape):
    """Stream rows to a one-byte mask; retain every zero/nonzero transition."""
    mask = np.empty(shape, dtype=np.uint8)
    count = 0
    with Path(path).open() as stream:
        for line in stream:
            if not line.strip():
                continue
            if count >= shape[0]:
                raise ValueError('prop has more rows than configured')
            values = np.fromstring(line, sep=' ')
            if values.size != shape[1] or not np.isfinite(values).all():
                raise ValueError(f'Invalid prop row {count + 1}: expected {shape[1]} finite values')
            mask[count] = values != 0
            count += 1
    if count != shape[0]:
        raise ValueError(f'prop has {count} rows, expected {shape[0]}')
    return mask


def boundary_segments(mask, bounds, spacing, block_rows=256):
    """March at level 0.5 in overlapping strips without downsampling the grid."""
    segments = []
    x = float(bounds['xmin']) + np.arange(mask.shape[1]) * spacing
    for start in range(0, mask.shape[0] - 1, block_rows):
        stop = min(start + block_rows + 1, mask.shape[0])
        z = mask[start:stop]
        if z.min() == z.max():
            continue
        y = float(bounds['ymin']) + np.arange(start, stop) * spacing
        generator = contourpy.contour_generator(x=x, y=y, z=z, name='serial')
        segments.extend(generator.lines(0.5))
    return segments



def save_text_matrix(path, grid, mask):
    """Write a phi-compatible gzip matrix, zero outside prop, one row at a time."""
    path = Path(path)
    if grid.ndim != 2 or grid.shape != mask.shape:
        raise ValueError('Matrix and prop mask must have the same 2D shape')
    temporary = path.with_suffix(path.suffix + '.tmp')
    try:
        with gzip.open(temporary, 'wt', encoding='utf-8', compresslevel=1) as stream:
            for index in range(grid.shape[0]):
                row = np.where(mask[index] != 0, grid[index], 0.0)
                if not np.isfinite(row).all():
                    raise ValueError(f'Non-finite active predictions in matrix row {index}')
                np.savetxt(stream, row[None, :], fmt='%.6f')
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
