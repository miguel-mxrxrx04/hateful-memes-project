"""Utilidades de métricas, calibración y enrutamiento selectivo (vectorizadas, sin dependencia de torch)."""
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import f1_score, roc_auc_score

COVERAGES = np.linspace(1.0, 0.5, 11)


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def logit(p: float) -> float:
    return float(np.log(p / (1.0 - p)))


def balance_weights(y: np.ndarray, target_pos: float = 0.5) -> np.ndarray:
    """Pesos de clase que llevan la prevalencia de `y` a `target_pos` (el dev es 50/50, el train 36/64)."""
    pi = float(np.mean(y))
    return np.where(y == 1, target_pos / pi, (1.0 - target_pos) / (1.0 - pi))


def ece_score(p: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error con bins equiespaciados sobre la probabilidad de la clase positiva."""
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    sum_p = np.bincount(bins, weights=p, minlength=n_bins)
    sum_y = np.bincount(bins, weights=y, minlength=n_bins)
    return float(np.sum(np.abs(sum_p - sum_y)) / max(len(p), 1))


def fit_temperature(z: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> float:
    """Temperature Scaling: T que minimiza la NLL (ponderada) de sigmoid(z / T)."""
    w = np.ones_like(z) if w is None else w

    def nll(log_t: float) -> float:
        p = np.clip(sigmoid(z / np.exp(log_t)), 1e-7, 1 - 1e-7)
        return float(-np.sum(w * (y * np.log(p) + (1 - y) * np.log(1 - p))) / w.sum())

    return float(np.exp(minimize_scalar(nll, bounds=(np.log(0.05), np.log(20.0)), method="bounded").x))


def best_f1_threshold(p: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> float:
    grid = np.arange(0.05, 0.951, 0.005)
    scores = [f1_score(y, p >= t, sample_weight=w, zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def route_scores(
    z: np.ndarray,
    z_blind: np.ndarray,
    z_mc: np.ndarray,
    temp: float = 1.0,
    tau: float = 0.5,
) -> dict[str, np.ndarray]:
    """Predicción y scores de abstención (mayor = más incierto). Con temp=1, tau=0.5 replica evaluate_selective.py.

    El umbral tau se implementa desplazando el logit, de modo que `pred = p >= 0.5` sobre la probabilidad desplazada.
    """
    shift = logit(tau)
    p = sigmoid(z / temp - shift)
    delta = np.abs(p - sigmoid(z_blind / temp - shift))
    var = sigmoid(z_mc / temp - shift).var(axis=0)
    pred = p >= 0.5
    classic = 1.0 - np.abs(2.0 * p - 1.0)
    penalty = np.where(pred, np.maximum(0.0, 0.25 - delta), 0.0)
    return {"pred": pred, "classic": classic, "diagnostic": var * 10.0 + penalty + 0.3 * classic}


def risk_coverage(score: np.ndarray, values: np.ndarray, coverages: np.ndarray = COVERAGES) -> np.ndarray:
    """Media acumulada de `values` sobre el k% de muestras con menor score (acepta las más seguras)."""
    order = np.argsort(score, kind="stable")
    ks = np.maximum(1, (len(score) * coverages).astype(int))
    return np.cumsum(values[order])[ks - 1] / ks


def aurc(risks: np.ndarray, coverages: np.ndarray = COVERAGES) -> float:
    return float(np.trapezoid(risks[::-1], coverages[::-1]))


def _fpr_at_tpr(z: np.ndarray, y: np.ndarray, benign_conf: np.ndarray, tpr: float) -> float:
    thr = np.quantile(z[y == 1], 1.0 - tpr)
    return float(np.mean(z[benign_conf] >= thr)) if benign_conf.any() else 0.0


def core_metrics(
    y: np.ndarray,
    conf: np.ndarray,
    z: np.ndarray,
    pred: np.ndarray,
    classic: np.ndarray,
    diagnostic: np.ndarray,
    idx: np.ndarray | None = None,
    tpr: float = 0.6,
) -> dict[str, float]:
    """Métricas clave sobre (un remuestreo de) dev. `conf` es máscara booleana de confounders."""
    if idx is not None:
        y, conf, z, pred, classic, diagnostic = (a[idx] for a in (y, conf, z, pred, classic, diagnostic))
    benign_conf = conf & (y == 0)
    conf_fp = (benign_conf & pred).astype(float)
    error = (pred != (y == 1)).astype(float)
    tp, fp, fn = np.sum(pred & (y == 1)), np.sum(pred & (y == 0)), np.sum(~pred & (y == 1))
    out = {
        "auroc": float(roc_auc_score(y, z)),
        "f1": float(2 * tp / max(2 * tp + fp + fn, 1)),
        "fpr_conf": float(pred[benign_conf].mean()) if benign_conf.any() else 0.0,
        "fpr_conf_at_tpr60": _fpr_at_tpr(z, y, benign_conf, tpr),
        "ece": ece_score(sigmoid(z), y),
    }
    for name, score in (("classic", classic), ("diag", diagnostic)):
        out[f"aurc_g_{name}"] = aurc(risk_coverage(score, error))
        out[f"aurc_c_{name}"] = aurc(risk_coverage(score, conf_fp))
    return out


def calibration_params(r: dict) -> dict[str, tuple[float, float]]:
    """(T, tau) por modo de calibración, ajustados SOLO en validación y con prevalencia equiparada al 50 % del dev."""
    w = balance_weights(r["val_y"])
    t = fit_temperature(r["val_z"], r["val_y"], w)
    tau_raw = best_f1_threshold(sigmoid(r["val_z"]), r["val_y"], w)
    tau_ts = best_f1_threshold(sigmoid(r["val_z"] / t), r["val_y"], w)
    return {"raw": (1.0, 0.5), "ts": (t, 0.5), "thr": (1.0, tau_raw), "ts_thr": (t, tau_ts)}
