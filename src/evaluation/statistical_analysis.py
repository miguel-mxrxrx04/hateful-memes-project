"""Validación estadística: Bootstrap jerárquico conjunto (datos + semillas), Holm-Bonferroni y HITL.

Niveles de incertidumbre sobre `dev` o `dev_synth_stress` (B = 2000 réplicas estratificadas por etiqueta x confounder):
1. Bootstrap de datos (`ci95`, `p_boot`): media de S=3 semillas sobre remuestreos emparejados de datos.
2. Bootstrap conjunto datos + semillas (`ci95_joint`, `p_joint`): añade remuestreo multinomial de semillas
   con corrección insesgada de muestra finita sqrt(S/(S-1)).

Uso:
  PYTHONPATH=. ./.venv/bin/python src/evaluation/statistical_analysis.py               # validación base
  PYTHONPATH=. ./.venv/bin/python src/evaluation/statistical_analysis.py --synthetic   # validación ampliada (n=79 y N=500)
"""
import argparse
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
OUT_SYNTH_JSON = Path("results/metrics/statistical_validation_synthetic.json")
LAMBDAS = (10, 20, 50)
TEST_METRICS = ("fpr_conf", "fpr_conf_at_tpr60", "auroc", "f1", "ece", "aurc_c_diag")
CURVE_KEYS = ("global_risk", "conf_fp_rate", "fpr_conf", "lift") + tuple(f"cost_{lam}" for lam in LAMBDAS)


def _save_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    tmp.replace(path)


def _load_pack(pattern: str, prefix: str = "dev", mode: str = "raw") -> list[dict]:
    out = []
    for seed in SEEDS:
        r = dict(np.load(PRED_DIR / pattern.format(seed=seed)))
        temp, tau = calibration_params(r)[mode] if mode != "raw" else (1.0, 0.5)
        s = route_scores(r[f"{prefix}_z"], r[f"{prefix}_zb"], r[f"{prefix}_zmc"], temp, tau)
        out.append({"y": r[f"{prefix}_y"], "z": r[f"{prefix}_z"], **s})
    return out


def bootstrap_indices(y: np.ndarray, conf: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    strata = y.astype(int) * 2 + conf.astype(int)
    return np.concatenate([rng.choice(np.where(strata == s)[0], size=(B, int((strata == s).sum())))
                           for s in np.unique(strata)], axis=1)


def joint_from_seed_matrix(mat: np.ndarray, w: np.ndarray) -> np.ndarray:
    s = mat.shape[0]
    mean = mat.mean(axis=0, keepdims=True)
    return np.sum(w * (mean + np.sqrt(s / max(s - 1, 1)) * (mat - mean)), axis=0)


def coverage_curves(y: np.ndarray, conf: np.ndarray, pred: np.ndarray, score: np.ndarray,
                    idx: np.ndarray | None = None) -> dict[str, np.ndarray]:
    if idx is not None:
        y, conf, pred, score = y[idx], conf[idx], pred[idx], score[idx]
    n = len(y)
    order = np.argsort(score, kind="stable")
    ks = np.maximum(1, (n * COVERAGES).astype(int))
    fp_conf = (conf & (y == 0) & pred)[order].astype(float)
    cum_fp, cum_ben = np.cumsum(fp_conf)[ks - 1], np.cumsum((conf & (y == 0))[order])[ks - 1]
    total_fp = fp_conf.sum()
    q_prec = (total_fp - cum_fp) / np.maximum(n - ks, 1)
    curves = {
        "global_risk": np.cumsum((pred != (y == 1))[order])[ks - 1] / ks,
        "conf_fp_rate": cum_fp / ks,
        "fpr_conf": cum_fp / np.maximum(cum_ben, 1),
        "lift": np.where(n - ks > 0, q_prec / max(total_fp / n, 1e-12), 1.0),
    }
    for lam in LAMBDAS:
        curves[f"cost_{lam}"] = lam * cum_fp / n + (n - ks) / n
    return curves


def ci(x: np.ndarray) -> list[float]:
    return [round(float(v), 4) for v in np.percentile(x, [2.5, 97.5], axis=0)]


def summarize(point: float, boot_d: np.ndarray, boot_j: np.ndarray, seed_sd: float | None = None) -> dict:
    res = {"mean": round(float(point), 4), "ci95": ci(boot_d), "ci95_joint": ci(boot_j)}
    if seed_sd is not None:
        res["seed_std"] = round(float(seed_sd), 4)
    return res


def paired_p(diff: np.ndarray) -> float:
    lo, hi = (np.sum(diff <= 0) + 1) / (len(diff) + 1), (np.sum(diff >= 0) + 1) / (len(diff) + 1)
    return round(float(min(1.0, 2 * min(lo, hi))), 4)


def diff_entry(pa: float, pb: float, da: np.ndarray, db: np.ndarray, ja: np.ndarray, jb: np.ndarray) -> dict:
    dd, dj = da - db, ja - jb
    return {"value_first": round(float(pa), 4), "value_second": round(float(pb), 4), "diff": round(float(pa - pb), 4),
            "ci95": ci(dd), "p_boot": paired_p(dd), "ci95_joint": ci(dj), "p_joint": paired_p(dj)}


def holm_adjust(items: list[dict], p_key: str = "p_joint") -> list[dict]:
    """Ajuste secuencial step-down de Holm-Bonferroni (FWER alpha = 0.05)."""
    m = len(items)
    pvals = np.array([float(it[p_key]) for it in items])
    order = np.argsort(pvals, kind="stable")
    adj_s = np.minimum(1.0, np.maximum.accumulate([(m - i) * pvals[idx] for i, idx in enumerate(order)]))
    adj = np.empty(m)
    adj[order] = adj_s
    return [{**it, "p_holm": round(float(pa), 4), "reject_fwer05": bool(round(float(pa), 4) < 0.05)}
            for it, pa in zip(items, adj)]


def mcnemar(a: list[dict], b: list[dict], mask: np.ndarray) -> dict:
    fa = (np.mean([m["pred"] for m in a], axis=0) >= 0.5)[mask]
    fb = (np.mean([m["pred"] for m in b], axis=0) >= 0.5)[mask]
    only_a, only_b = int(np.sum(fa & ~fb)), int(np.sum(fb & ~fa))
    p = 1.0 if only_a + only_b == 0 else float(binomtest(min(only_a, only_b), only_a + only_b, 0.5).pvalue)
    return {"fp_only_first": only_a, "fp_only_second": only_b, "n_benign_conf": int(mask.sum()), "p": round(p, 4)}


def evaluate_suite(models: dict[str, list[dict]], conf: np.ndarray, rng: np.random.Generator,
                   routing_models: list[str], pairs: list[tuple[str, str]]) -> dict:
    """Ejecuta Bootstrap conjunto (datos + semillas), pruebas pareadas, curvas Risk-Coverage y óptimo HITL."""
    y = next(iter(models.values()))[0]["y"]
    mask = conf & (y == 0)
    idx = bootstrap_indices(y, conf, rng)
    w_mod = {n: rng.multinomial(len(SEEDS), np.full(len(SEEDS), 1.0 / len(SEEDS)), size=B).T / float(len(SEEDS)) for n in models}

    point, seed_sd, b_data, b_joint = {}, {}, {}, {}
    for n, ps in models.items():
        raw_rows = [core_metrics(y, conf, m["z"], m["pred"], m["classic"], m["diagnostic"]) for m in ps]
        point[n] = {k: float(np.mean([r[k] for r in raw_rows])) for k in raw_rows[0]}
        seed_sd[n] = {k: float(np.std([r[k] for r in raw_rows], ddof=1)) for k in raw_rows[0]}
        boot_rows = [[core_metrics(y, conf, m["z"], m["pred"], m["classic"], m["diagnostic"], idx[b]) for b in range(B)] for m in ps]
        mats = {k: np.array([[r[k] for r in sr] for sr in boot_rows]) for k in raw_rows[0]}
        b_data[n] = {k: mats[k].mean(axis=0) for k in mats}
        b_joint[n] = {k: joint_from_seed_matrix(mats[k], w_mod[n]) for k in mats}

    tests = []
    for a, b in dict.fromkeys(pairs):
        for k in TEST_METRICS:
            tests.append({"first": a, "second": b, "metric": k,
                          **diff_entry(point[a][k], point[b][k], b_data[a][k], b_data[b][k], b_joint[a][k], b_joint[b][k])})
        tests.append({"first": a, "second": b, "metric": "fpr_conf_mcnemar", **mcnemar(models[a], models[b], mask)})

    routing, hitl = {}, {}
    ref_covs = {"0.9": 2, "0.8": 4, "0.7": 6}
    feasible = [i for i, c in enumerate(COVERAGES) if c >= 0.7]
    for name in dict.fromkeys(routing_models):
        ps, wm = models[name], w_mod[name]
        mats = {s: {k: np.array([[r[k] for r in sr] for sr in [[coverage_curves(y, conf, m["pred"], m[s], idx[b]) for b in range(B)] for m in ps]])
                    for k in CURVE_KEYS} for s in ("classic", "diagnostic")}
        bd = {s: {k: mats[s][k].mean(axis=0) for k in CURVE_KEYS} for s in mats}
        bj = {s: {k: np.stack([joint_from_seed_matrix(mats[s][k][:, :, i], wm) for i in range(len(COVERAGES))], axis=1)
                  for k in CURVE_KEYS} for s in mats}
        pc = {s: {k: np.mean([coverage_curves(y, conf, m["pred"], m[s])[k] for m in ps], axis=0) for k in CURVE_KEYS} for s in mats}

        routing[name] = {
            "aurc": {k: diff_entry(point[name][f"aurc_{k}_diag"], point[name][f"aurc_{k}_classic"],
                                   b_data[name][f"aurc_{k}_diag"], b_data[name][f"aurc_{k}_classic"],
                                   b_joint[name][f"aurc_{k}_diag"], b_joint[name][f"aurc_{k}_classic"]) for k in ("c", "g")},
            "coverage": {c: {k: diff_entry(pc["diagnostic"][k][i], pc["classic"][k][i], bd["diagnostic"][k][:, i],
                                           bd["classic"][k][:, i], bj["diagnostic"][k][:, i], bj["classic"][k][:, i])
                             for k in ("global_risk", "conf_fp_rate", "fpr_conf")} for c, i in ref_covs.items()},
        }
        curves = {s: {f"{COVERAGES[i]:.2f}": {k: summarize(pc[s][k][i], bd[s][k][:, i], bj[s][k][:, i]) for k in CURVE_KEYS}
                      for i in range(len(COVERAGES))} for s in mats}
        rec = {}
        for lam in LAMBDAS:
            key = f"cost_{lam}"
            bi = min(feasible, key=lambda i: pc["diagnostic"][key][i])
            rec[f"lambda_{lam}"] = {
                "coverage": round(float(COVERAGES[bi]), 2), "review_fraction": round(float(1 - COVERAGES[bi]), 2),
                "cost_full_automation": round(float(pc["diagnostic"][key][0]), 4),
                "cost_at_operating_point": round(float(pc["diagnostic"][key][bi]), 4),
                "cost_reduction": summarize(pc["diagnostic"][key][0] - pc["diagnostic"][key][bi],
                                            bd["diagnostic"][key][:, 0] - bd["diagnostic"][key][:, bi],
                                            bj["diagnostic"][key][:, 0] - bj["diagnostic"][key][:, bi]),
                "queue_lift": summarize(pc["diagnostic"]["lift"][bi], bd["diagnostic"]["lift"][:, bi], bj["diagnostic"]["lift"][:, bi]),
                "residual_fpr_conf": summarize(pc["diagnostic"]["fpr_conf"][bi], bd["diagnostic"]["fpr_conf"][:, bi], bj["diagnostic"]["fpr_conf"][:, bi]),
            }
        hitl[name] = {"curves": curves, "recommendation": rec}

    return {"n_samples": int(len(y)), "n_benign_confounders": int(mask.sum()),
            "models": {n: {k: summarize(point[n][k], b_data[n][k], b_joint[n][k], seed_sd[n][k]) for k in point[n]} for n in models},
            "paired_tests": tests, "routing_diag_vs_classic": routing, "hitl": hitl}


def _hitl_family(routing: dict, names: list[str], tag: str = "") -> list[dict]:
    fam = []
    pfx = f"{tag}: " if tag else ""
    for n in dict.fromkeys(names):
        rc = routing[n]["aurc"]["c"]
        fam.append({"hypothesis": f"{n}: Diagnóstico vs Clásico ({pfx}AURC Confounders)",
                    "diff": rc["diff"], "ci95_joint": rc["ci95_joint"], "p_boot": rc["p_boot"], "p_joint": rc["p_joint"]})
        for cov in ("0.9", "0.8", "0.7"):
            rv = routing[n]["coverage"][cov]["fpr_conf"]
            fam.append({"hypothesis": f"{n}: Diagnóstico vs Clásico ({pfx}FPR Conf. @ cob={int(float(cov)*100)}%)",
                        "diff": rv["diff"], "ci95_joint": rv["ci95_joint"], "p_boot": rv["p_boot"], "p_joint": rv["p_joint"]})
    return fam


def _model_family(tests: list[dict], pairs: list[tuple[str, str]], tag: str = "") -> list[dict]:
    find = lambda a, b, k: next(t for t in tests if t["first"] == a and t["second"] == b and t["metric"] == k)
    pfx = f"{tag}: " if tag else ""
    return [{"hypothesis": f"{a} vs {b} ({pfx}FPR Conf. @ TPR=0.60)",
             **{k: find(a, b, "fpr_conf_at_tpr60")[k] for k in ("diff", "ci95_joint", "p_boot", "p_joint")}}
            for a, b in pairs]


def run() -> None:
    """Validación estadística oficial sobre `dev` (sin aumentación sintética)."""
    win = json.load(open(ITER_JSON))["winner"]
    conf = np.zeros(500, dtype=bool)
    conf[json.load(open("data/processed/dev_confounders.json"))] = True

    specs = {k: (k, "raw") for k in ("text_only", "clip_concat", "clip_hadamard", "clip_interaction")}
    exploratory = "best_iterated" if (win["variant"], win["mode"]) != ("clip_interaction", "raw") else "clip_interaction"
    if exploratory != "clip_interaction":
        specs[exploratory] = (win["variant"], win["mode"])
    confirmatory = "final_candidate" if FINAL_JSON.exists() and (PRED_DIR / "F_md0.35_ls0.05_seed42.npz").exists() else None
    if confirmatory:
        specs[confirmatory] = ("F_md0.35_ls0.05", "raw")
    final = confirmatory or exploratory

    models = {k: _load_pack(f"{v}_seed{{seed}}.npz", "dev", m) for k, (v, m) in specs.items()}
    pairs = [("clip_interaction", "text_only"), ("clip_interaction", "clip_concat"), ("clip_interaction", "clip_hadamard")]
    for cand in dict.fromkeys([exploratory, final]):
        if cand != "clip_interaction":
            pairs += [(cand, b) for b in ("clip_interaction", "text_only", "clip_concat", "clip_hadamard")]
    if confirmatory and exploratory not in ("clip_interaction", confirmatory):
        pairs.append((confirmatory, exploratory))

    suite = evaluate_suite(models, conf, np.random.default_rng(2026), ["clip_interaction", exploratory, final], pairs)
    find = lambda a, b, k: next(t for t in suite["paired_tests"] if t["first"] == a and t["second"] == b and t["metric"] == k)

    model_pairs = [("clip_interaction", "text_only"), ("clip_interaction", "clip_concat"), ("clip_interaction", "clip_hadamard")]
    if confirmatory:
        model_pairs += [(confirmatory, "text_only"), (confirmatory, "clip_concat"), (confirmatory, "clip_interaction")]
    fam_m = _model_family(suite["paired_tests"], model_pairs)
    fam_h = _hitl_family(suite["routing_diag_vs_classic"], ["clip_interaction", final])
    fam_c = [{"hypothesis": f"{confirmatory} vs clip_interaction ({lab})", "metric": k,
              **{f: find(confirmatory, "clip_interaction", k)[f] for f in ("diff", "ci95_joint", "p_boot", "p_joint")}}
             for k, lab in [("auroc", "AUROC"), ("f1", "F1"), ("fpr_conf_at_tpr60", "FPR Conf. @ TPR=0.60"),
                            ("ece", "ECE"), ("aurc_c_diag", "AURC Conf. (Diagnóstico)")]] if confirmatory else []

    out = {
        "config": {
            "bootstrap_B": B, "stratified_by": "label x confounder",
            "joint_bootstrap": "two-level (stratified dev resample + finite-S rescaled multinomial over 3 seeds)",
            "multiple_testing": "Holm-Bonferroni step-down on joint bootstrap p-values (FWER alpha=0.05)",
            "seeds": SEEDS, "n_dev": suite["n_samples"], "n_confounders": int(conf.sum()),
            "n_benign_confounders": suite["n_benign_confounders"], "winner_rule": win,
            "exploratory_winner": exploratory, "confirmatory_model": confirmatory, "final_model": final,
            "specs": {k: {"variant": v, "mode": m} for k, (v, m) in specs.items()},
        },
        **{k: suite[k] for k in ("models", "paired_tests", "routing_diag_vs_classic", "hitl")},
        "holm_bonferroni": {
            "confirmatory_candidate_vs_baseline": holm_adjust(fam_c) if fam_c else [],
            "confounder_model_comparisons": holm_adjust(fam_m),
            "hitl_diagnostic_vs_classic": holm_adjust(fam_h),
            "omnibus_all_primary_confounders_and_hitl": holm_adjust(fam_m + fam_h),
        },
    }
    _save_json(OUT_JSON, out)
    print(f"Guardado {OUT_JSON} (final={final})")


def run_synthetic() -> None:
    """Validación ampliada separando benchmark humano oficial (n=79) y banco sintético (N=500)."""
    conf_h = np.zeros(500, dtype=bool)
    conf_h[json.load(open("data/processed/dev_confounders.json"))] = True
    conf_s = np.load("data/processed/dev_synth_stress.npz")["conf_mask"].astype(bool)

    names = ["text_only", "clip_concat", "clip_interaction", "F_md0.35_ls0.05"]
    m_h = {f"{n}_{s}": _load_pack(f"{n}_{'presynth_stress' if s == 'pre' else 'synth'}_seed{{seed}}.npz", "dev")
           for n in names for s in ("pre", "synth")}
    m_s = {f"{n}_{s}": _load_pack(f"{n}_{'presynth_stress' if s == 'pre' else 'synth'}_seed{{seed}}.npz", "stress")
           for n in names for s in ("pre", "synth")}

    pairs = [(f"{n}_synth", f"{n}_pre") for n in names] + [
        ("F_md0.35_ls0.05_synth", "text_only_synth"), ("F_md0.35_ls0.05_synth", "clip_concat_synth"),
        ("F_md0.35_ls0.05_synth", "clip_interaction_synth"), ("F_md0.35_ls0.05_synth", "clip_interaction_pre"),
        ("clip_interaction_synth", "text_only_synth"), ("clip_interaction_synth", "clip_concat_synth"),
        ("F_md0.35_ls0.05_pre", "text_only_pre"), ("F_md0.35_ls0.05_pre", "clip_concat_pre"),
        ("F_md0.35_ls0.05_pre", "clip_interaction_pre"),
    ]
    r_targets = ["clip_interaction_pre", "F_md0.35_ls0.05_pre", "clip_interaction_synth", "F_md0.35_ls0.05_synth"]
    rng = np.random.default_rng(2026)
    human_res = evaluate_suite(m_h, conf_h, rng, r_targets, pairs)
    stress_res = evaluate_suite(m_s, conf_s, rng, r_targets, pairs)

    find_h = lambda a, b, k: next(t for t in human_res["paired_tests"] if t["first"] == a and t["second"] == b and t["metric"] == k)
    fam_h_pp = [{
        "hypothesis": f"{n}_synth vs {n}_pre (Human dev_79: FPR Conf. @ TPR=0.60)",
        "auroc_diff": find_h(f"{n}_synth", f"{n}_pre", "auroc")["diff"],
        "auroc_ci95_joint": find_h(f"{n}_synth", f"{n}_pre", "auroc")["ci95_joint"],
        "auroc_p_joint": find_h(f"{n}_synth", f"{n}_pre", "auroc")["p_joint"],
        **{k: find_h(f"{n}_synth", f"{n}_pre", "fpr_conf_at_tpr60")[k] for k in ("diff", "ci95_joint", "p_boot", "p_joint")},
    } for n in names]
    fam_h_m = _model_family(human_res["paired_tests"], [("F_md0.35_ls0.05_synth", "text_only_synth"),
                            ("F_md0.35_ls0.05_synth", "clip_concat_synth"), ("F_md0.35_ls0.05_synth", "clip_interaction_synth"),
                            ("clip_interaction_synth", "text_only_synth")], "Human dev_79")
    fam_s_pp = _model_family(stress_res["paired_tests"], [(f"{n}_synth", f"{n}_pre") for n in names], "Stress N=500")
    fam_s_m = _model_family(stress_res["paired_tests"], [("F_md0.35_ls0.05_synth", "text_only_synth"),
                            ("F_md0.35_ls0.05_synth", "clip_concat_synth"), ("F_md0.35_ls0.05_synth", "clip_interaction_synth"),
                            ("F_md0.35_ls0.05_synth", "clip_interaction_pre"), ("clip_interaction_synth", "text_only_synth"),
                            ("clip_interaction_synth", "clip_concat_synth")], "Stress N=500")
    fam_s_h = _hitl_family(stress_res["routing_diag_vs_classic"], ["clip_interaction_synth", "F_md0.35_ls0.05_synth"], "Stress N=500")

    ci_widths = {}
    for n in [f"{b}_synth" for b in names]:
        hd, sd = human_res["models"][n]["fpr_conf_at_tpr60"]["ci95"], stress_res["models"][n]["fpr_conf_at_tpr60"]["ci95"]
        hj, sj = human_res["models"][n]["fpr_conf_at_tpr60"]["ci95_joint"], stress_res["models"][n]["fpr_conf_at_tpr60"]["ci95_joint"]
        whd, wsd = round(hd[1] - hd[0], 4), round(sd[1] - sd[0], 4)
        whj, wsj = round(hj[1] - hj[0], 4), round(sj[1] - sj[0], 4)
        ci_widths[n] = {"human_n79_data_width": whd, "stress_n500_data_width": wsd, "data_width_reduction_ratio": round(whd / max(wsd, 1e-6), 2),
                        "human_n79_joint_width": whj, "stress_n500_joint_width": wsj, "joint_width_reduction_ratio": round(whj / max(wsj, 1e-6), 2)}

    out = {
        "config": {
            "bootstrap_B": B, "seeds": SEEDS,
            "joint_bootstrap": "two-level (stratified resample + finite-S rescaled multinomial over 3 seeds)",
            "multiple_testing": "Holm-Bonferroni step-down on joint bootstrap p-values (FWER alpha=0.05)",
            "human_benchmark": "dev.jsonl (n=500 total, n_conf=79 human benign confounders)",
            "synthetic_benchmark": "dev_synth_stress.npz (n=750 total: 250 real dev positives + N=500 synthetic benign confounders)",
        },
        "ci_width_comparison_fpr_at_tpr60": ci_widths,
        "human_benchmark_dev_79": human_res,
        "synthetic_stress_benchmark_500": stress_res,
        "holm_bonferroni": {
            "human_pre_vs_post_augmentation": holm_adjust(fam_h_pp),
            "human_post_synth_models": holm_adjust(fam_h_m),
            "stress_pre_vs_post_augmentation": holm_adjust(fam_s_pp),
            "stress_post_synth_models": holm_adjust(fam_s_m),
            "stress_hitl_diagnostic_vs_classic": holm_adjust(fam_s_h),
            "stress_omnibus_models_and_hitl": holm_adjust(fam_s_m + fam_s_h),
        },
    }
    _save_json(OUT_SYNTH_JSON, out)
    print(f"Guardado {OUT_SYNTH_JSON}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", action="store_true", help="Validación ampliada en dev_human_79 + dev_synth_stress")
    args = parser.parse_args()
    run_synthetic() if args.synthetic else run()
