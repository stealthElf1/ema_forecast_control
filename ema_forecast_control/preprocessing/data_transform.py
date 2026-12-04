'''
Feature-wise data transforms that a model fits on its training data and applies internally.

Supported methods:
- 'none':       identity
- 'zscore':     (x - mean) / std
- 'yeojohnson': Yeo-Johnson power transform (works with negative values, unlike Box-Cox),
                followed by z-scoring of the transformed values
- 'yeojohnson_only': Yeo-Johnson power transform without z-scoring afterwards
                (values keep roughly their original scale, e.g. -100...100)

All functions are NaN-safe: missing values stay missing.
'''

import numpy as np
import torch as tc
from scipy import stats

TRANSFORM_METHODS = ['none', 'zscore', 'yeojohnson', 'yeojohnson_only']
_YJ_METHODS = ('yeojohnson', 'yeojohnson_only')

_EPS = 1e-8


def fit_transform_params(data: tc.Tensor, method: str) -> dict[str, tc.Tensor]:
    '''
    Fit transform parameters per feature on data of shape (time x features).
    Returns tensors of shape (1 x features): lam, mean, std, x_min, x_max.
    '''
    if method not in TRANSFORM_METHODS:
        raise ValueError(f'Unknown data_transform "{method}". Choose one of {TRANSFORM_METHODS}.')

    x = data.detach().cpu().double().numpy()
    n_feat = x.shape[1]
    lam = np.ones(n_feat)
    mean = np.zeros(n_feat)
    std = np.ones(n_feat)
    x_min = np.full(n_feat, -np.inf)
    x_max = np.full(n_feat, np.inf)

    if method != 'none':
        for f in range(n_feat):
            col = x[:, f]
            col = col[~np.isnan(col)]
            if len(col) == 0:
                continue
            x_min[f], x_max[f] = col.min(), col.max()
            if method in _YJ_METHODS and len(col) > 2 and col.std() > 0:
                lam[f] = stats.yeojohnson_normmax(col)
                col = yeo_johnson(tc.from_numpy(col), tc.tensor(lam[f])).numpy()
            if method == 'yeojohnson_only':
                continue                            # no z-scoring: keep mean 0, std 1 (identity)
            mean[f] = col.mean()
            std[f] = col.std() if col.std() > 0 else 1.

    to_tensor = lambda a: tc.tensor(a, dtype=tc.float32).unsqueeze(0)
    return {'lam': to_tensor(lam), 'mean': to_tensor(mean), 'std': to_tensor(std),
            'x_min': to_tensor(x_min), 'x_max': to_tensor(x_max)}


def apply_transform(x: tc.Tensor, params: dict[str, tc.Tensor], method: str) -> tc.Tensor:
    ''' x has shape (... x features) '''
    if method == 'none':
        return x
    if method in _YJ_METHODS:
        x = yeo_johnson(x, params['lam'])
    return (x - params['mean']) / params['std']


def inverse_transform(y: tc.Tensor, params: dict[str, tc.Tensor], method: str) -> tc.Tensor:
    '''
    y has shape (... x features).
    For the Yeo-Johnson methods, the result is clipped to the range seen in training, because the inverse
    power transform can explode (or is undefined) for values far outside the training range.
    '''
    if method == 'none':
        return y
    x = y * params['std'] + params['mean']
    if method in _YJ_METHODS:
        x = yeo_johnson_inverse(x, params['lam'])
        x = tc.minimum(tc.maximum(x, params['x_min']), params['x_max'])
    return x


def yeo_johnson(x: tc.Tensor, lam: tc.Tensor) -> tc.Tensor:
    lam = lam.to(x.dtype)
    pos = x >= 0
    lam_is_0 = lam.abs() < _EPS
    lam_is_2 = (lam - 2).abs() < _EPS
    xp = tc.where(pos, x, tc.zeros_like(x))         # avoid NaN in the unused branch
    xn = tc.where(pos, tc.zeros_like(x), x)
    safe_lam = tc.where(lam_is_0, tc.ones_like(lam), lam)
    safe_2ml = tc.where(lam_is_2, tc.ones_like(lam), 2 - lam)
    y_pos = tc.where(lam_is_0, tc.log1p(xp), ((xp + 1) ** safe_lam - 1) / safe_lam)
    y_neg = tc.where(lam_is_2, -tc.log1p(-xn), -((1 - xn) ** safe_2ml - 1) / safe_2ml)
    return tc.where(pos, y_pos, y_neg)              # NaN in x stays NaN (pos is False, y_neg is NaN)


def yeo_johnson_inverse(y: tc.Tensor, lam: tc.Tensor) -> tc.Tensor:
    lam = lam.to(y.dtype)
    pos = y >= 0
    lam_is_0 = lam.abs() < _EPS
    lam_is_2 = (lam - 2).abs() < _EPS
    yp = tc.where(pos, y, tc.zeros_like(y))
    yn = tc.where(pos, tc.zeros_like(y), y)
    safe_lam = tc.where(lam_is_0, tc.ones_like(lam), lam)
    safe_2ml = tc.where(lam_is_2, tc.ones_like(lam), 2 - lam)
    base_pos = (yp * safe_lam + 1).clamp(min=_EPS)
    base_neg = (1 - safe_2ml * yn).clamp(min=_EPS)
    x_pos = tc.where(lam_is_0, tc.expm1(yp), base_pos ** (1 / safe_lam) - 1)
    x_neg = tc.where(lam_is_2, -tc.expm1(-yn), 1 - base_neg ** (1 / safe_2ml))
    x = tc.where(pos, x_pos, x_neg)
    return tc.where(y.isnan(), y, x)
