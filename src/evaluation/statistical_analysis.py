"""Validación estadística: Bootstrap conjunto (datos + semillas), Holm-Bonferroni y punto operativo HITL.

Calcula dos niveles de incertidumbre sobre `dev` (B = 2000 réplicas estratificadas por etiqueta x confounder):
1. Bootstrap de datos (`ci95`, `p_boot`): media de las 3 semillas sobre el mismo remuestreo de muestras.
2. Bootstrap jerárquico conjunto datos + semillas (`ci95_joint`, `p_joint`): añade el remuestreo multinomial de las S=3
   semillas con corrección insesgada sqrt(S/(S-1)) para muestras pequeñas de semillas.

Uso: PYTHONPATH=. python src/evaluation/statistical_analysis.py
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from src.evaluation.hitl_utils import COVERAGES, calibration_params, core_metrics, route_scores

B = 2000
SEEDS = [42, 1024, 2026]
PRED_DIR = Path("results/predictions")
ITER_JSON = Path("results/metrics/iterations_clip_interaction.json")
FINAL_JSON = Path("results/metrics/final_candidate_eval.json")
OUT_JSON = Path("results/metrics/statistical_validation.json")
LAMBDAS = (10, 20, 50)
TEST_METRICS = ("fpr_conf", "fpr_conf_at_tpr60", "auroc", "f1", "ece", "aurc_c_diag")
CURVE_KEYS = ("global_risk", "conf_fp_rate", "fpr_conf", "lift") + tuple(f"cost_{lam}" for lam in LAMBDAS)


def load_model(variant: str, mode: str) -> list[dict]:
    out = []
    for seed in SEEDS:
        r = dict(np.load(PRED_DIR / f"{variant}_seed{seed}.npz"))
        temp, tau = calibration_params(r)[mode]
        s = route_scores(r["dev_z"], r["dev_zb"], r["dev_zmc"], temp, tau)
        out.append({"y": r["dev_y"], "z": r["dev_z"], **s})
    return out


def bootstrap_indices(y: np.ndarray, conf: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    strata = y.astype(int) * 2 + conf.astype(int)
    parts = [rng.choice(np.where(strata == s)[0], size=(B, int((strata == s).sum()))) for s in np.unique(strata)]
    return np.concatenate(parts, axis=1)


def seed_weights(n_seeds: int, rng: np.random.Generator) -> np.ndarray:
    """Pesos multinomiales (S, B) para el bootstrap jerárquico sobre semillas."""
    return rng.multinomial(n_seeds, np.full(n_seeds, 1.0 / n_seeds), size=B).T / float(n_seeds)


def joint_from_seed_matrix(mat: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Combina matriz (S, B) con pesos de semilla (S, B) aplicando corrección finita sqrt(S/(S-1))."""
    s = mat.shape[0]
    mean = mat.mean(axis=0, keepdims=True)
    rescaled = mean + np.sqrt(s / max(s - 1, 1)) * (mat - mean)
    return np.sum(w * rescaled, axis=0)


def coverage_curves(y, conf, pred, score, idx=None) -> dict[str, np.ndarray]:
    if idx is not None:
        y, conf, pred, score = y[idx], conf[idx], pred[idx], score[idx]
    n = len(y)
    order = np.argsort(score, kind="stable")
    ks = np.maximum(1, (n * COVERAGES).astype(int))
    fp_conf = (conf & (y == 0) & pred)[order].astype(float)
    cum_fp = np.cumsum(fp_conf)[ks - 1]
    cum_benign = np.cumsum((conf & (y == 0))[order])[ks - 1]
    total_fp = fp_conf.sum()
    queue_prec = (total_fp - cum_fp) / np.maximum(n - ks, 1)
    curves = {
        "global_risk": np.cumsum((pred != (y == 1))[order])[ks - 1] / ks,
        "conf_fp_rate": cum_fp / ks,
        "fpr_conf": cum_fp / np.maximum(cum_benign, 1),
        "lift": np.where(n - ks > 0, queue_prec / max(total_fp / n, 1e-12), 1.0),
    }
    for lam in LAMBDAS:
        curves[f"cost_{lam}"] = lam * cum_fp / n + (n - ks) / n
    return curves


def ci(x: np.ndarray) -> list[float]:
    return [round(float(v), 4) for v in np.percentile(x, [2.5, 97.5], axis=0)]


def summarize(point: float, boot_data: np.ndarray, boot_joint: np.ndarray | None = None, seed_sd: float | None = None) -> dict:
    res = {"mean": round(float(point), 4), "ci95": ci(boot_data)}
    if boot_joint is not None:
        res["ci95_joint"] = ci(boot_joint)
    if seed_sd is not None:
        res["seed_std"] = round(float(seed_sd), 4)
    return res


def paired_p(diff: np.ndarray) -> float:
    lo, hi = (np.sum(diff <= 0) + 1) / (len(diff) + 1), (np.sum(diff >= 0) + 1) / (len(diff) + 1)
    return round(float(min(1.0, 2 * min(lo, hi))), 4)


def holm_adjust(items: list[dict], p_key: str = "p_joint") -> list[dict]:
    """Corrección step-down de Holm-Bonferroni sobre una familia de contrastes."""
    m = len(items)
    pvals = np.array([float(it[p_key]) for it in items])
    order = np.argsort(pvals, kind="stable")
    adj_sorted = np.minimum(1.0, np.maximum.accumulate([(m - i) * pvals[idx] for i, idx in enumerate(order)]))
    adj = np.empty(m)
    adj[order] = adj_sorted
    out = []
    for it, p_adj in zip(items, adj):
        p_r = round(float(p_adj), 4)
        out.append({**it, "p_holm": p_r, "reject_fwer05": bool(p_r < 0.05)})
    return out


def mcnemar(a: list[dict], b: list[dict], mask: np.ndarray) -> dict:
    fa = (np.mean([m["pred"] for m in a], axis=0) >= 0.5)[mask]
    fb = (np.mean([m["pred"] for m in b], axis=0) >= 0.5)[mask]
    only_a, only_b = int(np.sum(fa & ~fb)), int(np.sum(fb & ~fa))
    p = 1.0 if only_a + only_b == 0 else float(binomtest(min(only_a, only_b), only_a + only_b, 0.5).pvalue)
    return {"fp_only_first": only_a, "fp_only_second": only_b, "n_benign_conf": int(mask.sum()), "p": round(p, 4)}


def point_and_sd_core(per_seed: list[dict], y: np.ndarray, conf: np.ndarray) -> tuple[dict, dict]:
    rows = [core_metrics(y, conf, m["z"], m["pred"], m["classic"], m["diagnostic"]) for m in per_seed]
    means = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    sds = {k: float(np.std([r[k] for r in rows], ddof=1)) for k in rows[0]}
    return means, sds


def boot_core_matrices(per_seed: list[dict], y: np.ndarray, conf: np.ndarray, idx: np.ndarray) -> dict[str, np.ndarray]:
    rows = [[core_metrics(y, conf, m["z"], m["pred"], m["classic"], m["diagnostic"], idx[b]) for b in range(B)]
            for m in per_seed]
    return {k: np.array([[r[k] for r in seed_rows] for seed_rows in rows]) for k in rows[0][0]}


def boot_curve_matrices(per_seed: list[dict], strategy: str, y: np.ndarray, conf: np.ndarray, idx: np.ndarray) -> dict[str, np.ndarray]:
    rows = [[coverage_curves(y, conf, m["pred"], m[strategy], idx[b]) for b in range(B)] for m in per_seed]
    return {k: np.array([[r[k] for r in seed_rows] for seed_rows in rows]) for k in CURVE_KEYS}


def diff_entry(pa: float, pb: float, da: np.ndarray, db: np.ndarray, ja: np.ndarray, jb: np.ndarray) -> dict:
    dd, dj = da - db, ja - jb
    return {
        "value_first": round(float(pa), 4),
        "value_second": round(float(pb), 4),
        "diff": round(float(pa - pb), 4),
        "ci95": ci(dd),
        "p_boot": paired_p(dd),
        "ci95_joint": ci(dj),
        "p_joint": paired_p(dj),
    }


def run() -> None:
    it = json.load(open(ITER_JSON))
    win = it["winner"]
    conf = np.zeros(500, dtype=bool)
    conf[json.load(open("data/processed/dev_confounders.json"))] = True

    specs: dict[str, tuple[str, str]] = {
        "text_only": ("text_only", "raw"),
        "clip_concat": ("clip_concat", "raw"),
        "clip_hadamard": ("clip_hadamard", "raw"),
        "clip_interaction": ("clip_interaction", "raw"),
    }
    exploratory = "clip_interaction"
    if (win["variant"], win["mode"]) != ("clip_interaction", "raw"):
        exploratory = "best_iterated"
        specs[exploratory] = (win["variant"], win["mode"])

    confirmatory = None
    if FINAL_JSON.exists() and (PRED_DIR / "F_md0.35_ls0.05_seed42.npz").exists():
        confirmatory = "final_candidate"
        specs[confirmatory] = ("F_md0.35_ls0.05", "raw")

    final = confirmatory or exploratory
    models = {k: load_model(v, m) for k, (v, m) in specs.items()}
    y = models["text_only"][0]["y"]
    mask = conf & (y == 0)

    rng = np.random.default_rng(2026)
    idx = bootstrap_indices(y, conf, rng)
    # Pesos de semilla independientes por modelo para reflejar ruido independiente de inicialización entre modelos
    w_model = {n: seed_weights(len(SEEDS), rng) for n in models}

    point, seed_sd, b_data, b_joint = {}, {}, {}, {}
    for n, ps in models.items():
        point[n], seed_sd[n] = point_and_sd_core(ps, y, conf)
        mats = boot_core_matrices(ps, y, conf, idx)
        b_data[n] = {k: mats[k].mean(axis=0) for k in mats}
        b_joint[n] = {k: joint_from_seed_matrix(mats[k], w_model[n]) for k in mats}

    out: dict = {
        "config": {
            "bootstrap_B": B,
            "stratified_by": "label x confounder",
            "joint_bootstrap": "two-level (stratified dev resample + finite-S rescaled multinomial over 3 seeds)",
            "multiple_testing": "Holm-Bonferroni step-down on joint bootstrap p-values (FWER alpha=0.05)",
            "seeds": SEEDS,
            "n_dev": len(y),
            "n_confounders": int(conf.sum()),
            "n_benign_confounders": int(mask.sum()),
            "winner_rule": win,
            "exploratory_winner": exploratory,
            "confirmatory_model": confirmatory,
            "final_model": final,
            "specs": {k: {"variant": v, "mode": m} for k, (v, m) in specs.items()},
        },
        "models": {
            n: {k: summarize(point[n][k], b_data[n][k], b_joint[n][k], seed_sd[n][k]) for k in point[n]}
            for n in models
        },
    }

    # 2a) Pruebas pareadas entre modelos
    pair_list = [
        ("clip_interaction", "text_only"),
        ("clip_interaction", "clip_concat"),
        ("clip_interaction", "clip_hadamard"),
    ]
    for cand in dict.fromkeys([exploratory, final]):
        if cand != "clip_interaction":
            pair_list += [
                (cand, "clip_interaction"),
                (cand, "text_only"),
                (cand, "clip_concat"),
                (cand, "clip_hadamard"),
            ]
    if confirmatory and exploratory not in ("clip_interaction", confirmatory):
        pair_list.append((confirmatory, exploratory))

    tests = []
    for a, b in dict.fromkeys(pair_list):
        for k in TEST_METRICS:
            tests.append({
                "first": a, "second": b, "metric": k,
                **diff_entry(point[a][k], point[b][k], b_data[a][k], b_data[b][k], b_joint[a][k], b_joint[b][k]),
            })
        tests.append({"first": a, "second": b, "metric": "fpr_conf_mcnemar", **mcnemar(models[a], models[b], mask)})
    out["paired_tests"] = tests

    # 2b) Enrutamiento Diagnóstico vs Clásico + 3) Punto operativo HITL
    routing, hitl = {}, {}
    ref_covs = {"0.9": 2, "0.8": 4, "0.7": 6}
    for name in dict.fromkeys(["clip_interaction", exploratory, final]):
        ps = models[name]
        wm = w_model[name]
        mats = {s: boot_curve_matrices(ps, s, y, conf, idx) for s in ("classic", "diagnostic")}
        bd = {s: {k: mats[s][k].mean(axis=0) for k in CURVE_KEYS} for s in mats}
        bj = {s: {k: np.stack([joint_from_seed_matrix(mats[s][k][:, :, i], wm) for i in range(len(COVERAGES))], axis=1)
                  for k in CURVE_KEYS} for s in mats}
        pc = {s: {k: np.mean([coverage_curves(y, conf, m["pred"], m[s])[k] for m in ps], axis=0) for k in CURVE_KEYS}
              for s in mats}

        routing[name] = {
            "aurc": {
                k: diff_entry(
                    point[name][f"aurc_{k}_diag"], point[name][f"aurc_{k}_classic"],
                    b_data[name][f"aurc_{k}_diag"], b_data[name][f"aurc_{k}_classic"],
                    b_joint[name][f"aurc_{k}_diag"], b_joint[name][f"aurc_{k}_classic"],
                )
                for k in ("c", "g")
            },
            "coverage": {
                c: {
                    k: diff_entry(
                        pc["diagnostic"][k][i], pc["classic"][k][i],
                        bd["diagnostic"][k][:, i], bd["classic"][k][:, i],
                        bj["diagnostic"][k][:, i], bj["classic"][k][:, i],
                    )
                    for k in ("global_risk", "conf_fp_rate", "fpr_conf")
                }
                for c, i in ref_covs.items()
            },
        }
        curves = {
            s: {
                f"{COVERAGES[i]:.2f}": {
                    k: summarize(pc[s][k][i], bd[s][k][:, i], bj[s][k][:, i]) for k in CURVE_KEYS
                }
                for i in range(len(COVERAGES))
            }
            for s in mats
        }
        feasible = [i for i, c in enumerate(COVERAGES) if c >= 0.7]
        rec = {}
        for lam in LAMBDAS:
            key = f"cost_{lam}"
            best_i = min(feasible, key=lambda i: pc["diagnostic"][key][i])
            gain_d = bd["diagnostic"][key][:, 0] - bd["diagnostic"][key][:, best_i]
            gain_j = bj["diagnostic"][key][:, 0] - bj["diagnostic"][key][:, best_i]
            rec[f"lambda_{lam}"] = {
                "coverage": round(float(COVERAGES[best_i]), 2),
                "review_fraction": round(float(1 - COVERAGES[best_i]), 2),
                "cost_full_automation": round(float(pc["diagnostic"][key][0]), 4),
                "cost_at_operating_point": round(float(pc["diagnostic"][key][best_i]), 4),
                "cost_reduction": summarize(pc["diagnostic"][key][0] - pc["diagnostic"][key][best_i], gain_d, gain_j),
                "queue_lift": summarize(pc["diagnostic"]["lift"][best_i], bd["diagnostic"]["lift"][:, best_i], bj["diagnostic"]["lift"][:, best_i]),
                "residual_fpr_conf": summarize(pc["diagnostic"]["fpr_conf"][best_i], bd["diagnostic"]["fpr_conf"][:, best_i], bj["diagnostic"]["fpr_conf"][:, best_i]),
            }
        hitl[name] = {"curves": curves, "recommendation": rec}
    out["routing_diag_vs_classic"], out["hitl"] = routing, hitl

    # 4) Corrección por comparaciones múltiples (Holm-Bonferroni sobre p_joint)
    find_t = lambda a, b, k: next(t for t in tests if t["first"] == a and t["second"] == b and t["metric"] == k)

    fam_conf_models = []
    model_pairs = [("clip_interaction", "text_only"), ("clip_interaction", "clip_concat"), ("clip_interaction", "clip_hadamard")]
    if confirmatory:
        model_pairs += [(confirmatory, "text_only"), (confirmatory, "clip_concat"), (confirmatory, "clip_interaction")]
    for a, b in model_pairs:
        t = find_t(a, b, "fpr_conf_at_tpr60")
        fam_conf_models.append({
            "hypothesis": f"{a} vs {b} (FPR Confounders @ TPR=0.60)",
            "diff": t["diff"], "ci95_joint": t["ci95_joint"], "p_boot": t["p_boot"], "p_joint": t["p_joint"],
        })

    fam_hitl = []
    for name in dict.fromkeys(["clip_interaction", final]):
        rc = routing[name]["aurc"]["c"]
        fam_hitl.append({
            "hypothesis": f"{name}: Diagnóstico vs Clásico (AURC Confounders)",
            "diff": rc["diff"], "ci95_joint": rc["ci95_joint"], "p_boot": rc["p_boot"], "p_joint": rc["p_joint"],
        })
        for cov in ("0.9", "0.8", "0.7"):
            rv = routing[name]["coverage"][cov]["fpr_conf"]
            fam_hitl.append({
                "hypothesis": f"{name}: Diagnóstico vs Clásico (FPR Conf. @ cob={int(float(cov)*100)}%)",
                "diff": rv["diff"], "ci95_joint": rv["ci95_joint"], "p_boot": rv["p_boot"], "p_joint": rv["p_joint"],
            })

    fam_confirm = []
    if confirmatory:
        for k, label in [("auroc", "AUROC"), ("f1", "F1"), ("fpr_conf_at_tpr60", "FPR Conf. @ TPR=0.60"),
                         ("ece", "ECE"), ("aurc_c_diag", "AURC Conf. (Diagnóstico)")]:
            t = find_t(confirmatory, "clip_interaction", k)
            fam_confirm.append({
                "hypothesis": f"{confirmatory} vs clip_interaction ({label})",
                "metric": k, "diff": t["diff"], "ci95_joint": t["ci95_joint"], "p_boot": t["p_boot"], "p_joint": t["p_joint"],
            })

    out["holm_bonferroni"] = {
        "confirmatory_candidate_vs_baseline": holm_adjust(fam_confirm) if fam_confirm else [],
        "confounder_model_comparisons": holm_adjust(fam_conf_models),
        "hitl_diagnostic_vs_classic": holm_adjust(fam_hitl),
        "omnibus_all_primary_confounders_and_hitl": holm_adjust(fam_conf_models + fam_hitl),
    }

    tmp = OUT_JSON.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, indent=2), encoding="utf-8")
    tmp.replace(OUT_JSON)
    print(f"Guardado {OUT_JSON} (exploratory={exploratory}, confirmatory={confirmatory}, final={final})")


if __name__ == "__main__":
    run()
