"""Training-free intensity-fit features of ONE candidate mask: how well its labels explain the image.

All features are functions of (image, one mask); no other candidate, no GT, no training.

Channels (computed once per image, then shared by its candidates): raw intensity, local standard
deviation, gradient magnitude and a difference of Gaussians tuned to the structure size. Each
channel is quantised into equal-frequency bins of the *image* (mask-independent), so every channel
has the same marginal entropy and the features are invariant to monotonic intensity changes.
3D Cryo-ET filters act in-plane only (the missing wedge blurs Z).

Features (higher = better fit):
  mi_<ch>     mutual information I(channel; label) in nats, whole image/volume
  nmi_<ch>    I / H(label): share of the label entropy explained (less biased by class balance)
  mib_<ch>    MI inside the candidate's own boundary band (+-r px), where erosion/dilation errors live
  xmi_joint   cross-fitted information gain of the label given (intensity, gradient) bins: fit
              p(label | bins) on one half (even slices / checkerboard blocks), evaluate the log-loss
              gain over the label prior on the other half, and average both directions. Unlike plain
              MI it cannot reward a mask for memorising noise.
  js_int      Jensen-Shannon distance between the intensity histograms of the labels
              (binary: fg vs bg; multi-class: mean one-vs-rest over classes covering >= 0.1%)
"""

from __future__ import annotations

from typing import Dict

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial.distance import jensenshannon

CHANNEL_PARAMS: Dict[str, dict] = {
    # std window, gradient sigma, DoG sigmas (px), in-plane only, band radius
    "cryoet": dict(std_win=5, grad_sigma=1.0, dog=(2.0, 5.0), in_plane=True, band=2),  # vesicles 22-32 px
    "sct": dict(std_win=5, grad_sigma=1.0, dog=(2.0, 6.0), in_plane=False, band=2),
    "cryofib": dict(std_win=7, grad_sigma=1.5, dog=(3.0, 9.0), in_plane=False, band=3),
}
N_BINS = 64
_EPS = 1e-12


def _sig(s: float, ndim: int, in_plane: bool):
    return (0.0, s, s) if (ndim == 3 and in_plane) else s


def _quantise(x: np.ndarray, n_bins: int) -> np.ndarray:
    """Equal-frequency bin codes (uint8) from a strided subsample of x."""
    step = max(1, int(round((x.size / 2e6) ** (1.0 / x.ndim))))
    sub = x[tuple(slice(None, None, step) for _ in range(x.ndim))].ravel()
    edges = np.unique(np.quantile(sub, np.linspace(0, 1, n_bins + 1)[1:-1]))
    return np.searchsorted(edges, x, side="right").astype(np.uint8)


def image_channels(image: np.ndarray, dataset: str, n_bins: int = N_BINS) -> Dict[str, np.ndarray]:
    """Quantised channels (uint8 codes) of a float image (2D or 3D)."""
    p = CHANNEL_PARAMS[dataset]
    img = np.asarray(image, dtype=np.float32)
    nd, ip = img.ndim, p["in_plane"]
    ch = {"int": _quantise(img, n_bins)}
    w = p["std_win"]
    size = (1, w, w) if (nd == 3 and ip) else w
    m = ndi.uniform_filter(img, size)
    m2 = ndi.uniform_filter(img * img, size)
    ch["std"] = _quantise(np.sqrt(np.maximum(m2 - m * m, 0.0)), n_bins)
    del m, m2
    if nd == 3 and ip:
        g = np.zeros_like(img)
        for ax in (1, 2):
            g += ndi.gaussian_filter1d(ndi.gaussian_filter1d(img, p["grad_sigma"], axis=3 - ax), p["grad_sigma"],
                                       axis=ax, order=1) ** 2
        ch["grad"] = _quantise(np.sqrt(g), n_bins)
    else:
        ch["grad"] = _quantise(ndi.gaussian_gradient_magnitude(img, p["grad_sigma"]), n_bins)
    s1, s2 = p["dog"]
    dog = ndi.gaussian_filter(img, _sig(s1, nd, ip)) - ndi.gaussian_filter(img, _sig(s2, nd, ip))
    ch["dog"] = _quantise(dog, n_bins)
    return ch


def _mi_from_codes(codes: np.ndarray, labels: np.ndarray, n_bins: int, n_lab: int):
    """(MI, H(label)) in nats from aligned flat code/label arrays."""
    if codes.size == 0:
        return 0.0, 0.0
    joint = np.bincount(codes.astype(np.int64) * n_lab + labels, minlength=n_bins * n_lab).reshape(n_bins, n_lab)
    p = joint / joint.sum()
    pc, pl = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
    nz = p > 0
    mi = float((p[nz] * np.log(p[nz] / (pc @ pl)[nz])).sum())
    hl = float(-(pl[pl > 0] * np.log(pl[pl > 0])).sum())
    return max(mi, 0.0), hl


def _split_halves(shape) -> np.ndarray:
    """Boolean split: 3D even/odd slices, 2D 32-px checkerboard."""
    if len(shape) == 3:
        return np.broadcast_to((np.arange(shape[0]) % 2 == 0)[:, None, None], shape)
    yy = (np.arange(shape[0]) // 32)[:, None]
    xx = (np.arange(shape[1]) // 32)[None, :]
    return ((yy + xx) % 2 == 0)


def _xmi(codes: np.ndarray, labels: np.ndarray, half: np.ndarray, n_cells: int, n_lab: int) -> float:
    """Cross-fitted information gain (nats/voxel) of label given codes."""
    gains = []
    for fit_mask in (half, ~half):
        cf, lf = codes[fit_mask], labels[fit_mask]
        ce, le = codes[~fit_mask], labels[~fit_mask]
        if ce.size == 0 or cf.size == 0:
            continue
        joint = np.bincount(cf * n_lab + lf, minlength=n_cells * n_lab).reshape(n_cells, n_lab) + 0.5
        cond = joint / joint.sum(1, keepdims=True)
        prior = joint.sum(0) / joint.sum()
        gains.append(float(np.mean(np.log(cond[ce, le]) - np.log(prior[le]))))
    return float(np.mean(gains)) if gains else 0.0


def _band(mask: np.ndarray, multiclass: bool, r: int, in_plane: bool) -> np.ndarray:
    if multiclass:
        k = 2 * r + 1
        return ndi.maximum_filter(mask, size=k) != ndi.minimum_filter(mask, size=k)
    m = mask > 0
    if mask.ndim == 3 and in_plane:
        st = np.zeros((3, 3, 3), bool)
        st[1] = ndi.generate_binary_structure(2, 1)
    else:
        st = ndi.generate_binary_structure(mask.ndim, 1)
    return ndi.binary_dilation(m, st, iterations=r) & ~ndi.binary_erosion(m, st, iterations=r, border_value=1)


def intensity_fit_features(channels: Dict[str, np.ndarray], mask: np.ndarray, dataset: str, num_classes: int,
                           n_bins: int = N_BINS) -> Dict[str, float]:
    """All intensity-fit features of one candidate (see module docstring)."""
    p = CHANNEL_PARAMS[dataset]
    multiclass = num_classes > 2
    lab = (mask.astype(np.int64) if multiclass else (mask > 0).astype(np.int64)).ravel()
    n_lab = num_classes if multiclass else 2
    out: Dict[str, float] = {}
    band = _band(mask, multiclass, p["band"], p["in_plane"]).ravel()
    for name, codes in channels.items():
        c = codes.ravel()
        mi, hl = _mi_from_codes(c, lab, n_bins, n_lab)
        out[f"mi_{name}"] = mi
        out[f"nmi_{name}"] = mi / hl if hl > 0 else 0.0
        if name in ("int", "grad"):
            out[f"mib_{name}"] = _mi_from_codes(c[band], lab[band], n_bins, n_lab)[0]
    # cross-fitted gain with a coarse joint (intensity x gradient) code
    coarse = (channels["int"].astype(np.int64) * 16 // n_bins) * 16 + channels["grad"].astype(np.int64) * 16 // n_bins
    out["xmi_joint"] = _xmi(coarse.ravel(), lab, _split_halves(mask.shape).ravel(), 256, n_lab)
    # histogram separability of intensity
    hist = np.bincount(channels["int"].ravel().astype(np.int64) * n_lab + lab,
                       minlength=n_bins * n_lab).reshape(n_bins, n_lab).astype(np.float64)
    tot = hist.sum()
    js = []
    for c in (range(1, n_lab) if multiclass else [1]):
        if hist[:, c].sum() < 1e-3 * tot or hist[:, c].sum() == tot:
            continue
        rest = hist.sum(1) - hist[:, c]
        js.append(float(jensenshannon(hist[:, c] + _EPS, rest + _EPS)))
    out["js_int"] = float(np.mean(js)) if js else 0.0
    return out


INTENSITY_FEATURES = ["mi_int", "nmi_int", "mi_std", "nmi_std", "mi_grad", "nmi_grad", "mi_dog", "nmi_dog",
                      "mib_int", "mib_grad", "xmi_joint", "js_int"]
