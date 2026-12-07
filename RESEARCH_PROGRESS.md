# RESEARCH_PROGRESS — Consolidación Científica, Enriquecimiento Contrafactual y HITL (6 ECTS)

Estado de cierre: **2026-12-05** | Hardware: **NVIDIA RTX 5060 Ti (16 GB VRAM, pico < 0.04 GB en CLIP)** | Entorno: **`./.venv/bin/python` (`aapi_vision`)**.

---

## 1. Resumen Ejecutivo y Matriz de Decisiones (Rúbrica 6 ECTS)

| # | Decisión / Hipótesis Auditada | Justificación Metodológica | Evidencia Empírica Verificada (Sin *Leakage*) |
| :--- | :--- | :--- | :--- |
| 1 | **Arquitecturas (`ResNet+DistilBERT` vs. `CLIP` en 8 fusiones)** | Aislar si el colapso textual obedece a la fusión o al desalineamiento previo entre *backbones*. `clip_interaction` ($[\mathbf{v}\|\mathbf{t}\|\mathbf{v}\odot\mathbf{t}\||\mathbf{v}-\mathbf{t}|]$) captura consonancia e incongruencia. | `ResNet+DistilBERT` se estanca en el techo textual (`AUROC ~0.63`), mientras `CLIP` salta `+0.06` a `+0.08` AUROC y duplica `Visual Delta`. |
| 2 | **Protocolo sin fuga (`0.7241` vs. `0.6842`) y Regla v2** | Elegir época en `dev` sesga `AUROC` (`+0.04`); `FPR@0.5` premia clasificadores conservadores de bajo recall. Se impone partición `85/15` en `train` + regla v2 (`val_auroc` + `FPR@TPR60 + AURC_conf`). | `clip_interaction` cae de `0.7241` a `0.6842` sin fuga; la regla v2 descarta `C2_aux0.40` (artefacto de umbral) y selecciona `B3_md0.35`. |
| 3 | **Regularización (`md=0.35`, `ls=0.05`) y *Temperature Scaling*** | Bajar el umbral para maximizar F1 dispara `FPR Conf.` (`34.6% → 58.2%`). *Modality Dropout* fuerza uso visual y *Label Smoothing* estabiliza la calibración entre semillas. | `F_md0.35_ls0.05` eleva `F1` (`0.5796 → 0.6339`, **3.5× menos SD inter-semilla**), baja `ECE` (`0.1072 → 0.0826`; `0.0634` TS) y supera Holm-Bonferroni vs. `text_only` ($p_{\text{Holm}}=0.0360$). |
| 4 | **Aumentación contrafactual sintética disjunta (`train_synth=800`, `dev_synth_stress=500`)** | Superar la baja potencia estadística de $n=79$ *confounders* humanos y penalizar explícitamente el atajo léxico sin solapamiento entre splits. | **Cero degradación de `AUROC` humano** (`clip_interaction`: `0.6842 → 0.6924`), `FPR@60` humano cae a `0.3333` (`−7.60 pp`) y `0.3291` en `F_md0.35_ls0.05` ($p_{\text{Holm}}=0.0120$ vs. texto). En $N=500$, los IC 95 % se estrechan **`1.46×–1.97×`** y `text_only` queda anclado en `AUROC=0.5000`, `FPR@60=0.6000`. |
| 5 | **Enrutamiento Diagnóstico HITL ($\sigma^2_{\text{MC}} + \Delta_{\text{vis}}$, $\lambda=20$)** | Interceptar bloqueos positivos sin respaldo visual antes de ejecutar acciones autónomas, auditado con Bootstrap conjunto (`datos + 3 semillas`, $B=2000$) + Holm-Bonferroni. | Sobrevive **`8/8` tests** en `dev_human_79` ($p_{\text{Holm}} \in [0.0080, 0.0420]$) y **`4/4` tests** en `dev_synth_stress` ($N=500$) con `F_md0.35_ls0.05_synth` ($p_{\text{Holm}} \in [0.0080, 0.0420]$). Óptimo HITL ($\lambda=20$): **75 %–85 % automatizado** con ahorro neto significativo y *lift* `2.23×–2.50×`. |

---

## 2. Comparativa Antes vs. Después del Enriquecimiento Contrafactual (Humano $n=79$ vs. Sintético $N=500$)

Protocolo estricto sin fuga (`src/data/generate_synthetic_confounders.py` + `src/training/train_synthetic_confounders.py`, 3 semillas: `42, 1024, 2026`, `train_85 = 7225` + `train_synth = 800`, `pos_weight = 2.0949`, época elegida exclusivamente en `val_15 = 1275`):

| Modelo | Régimen | Human `AUROC` ($n=500$) | Human `FPR@TPR60` ($n=79$) | Stress `AUROC` ($N=750$) | Stress `FPR@TPR60` ($N=500$) | Stress `AURC Conf.` Clás. $\rightarrow$ Diag. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `text_only` | Pre-Synth | `0.6249 ± 0.0025` | `0.5738 ± 0.0119` | `0.5000 ± 0.0000` | `0.6000 ± 0.0000` | `0.1226 → 0.0673` |
| `text_only` | `+train_synth` | `0.6224 ± 0.0031` | `0.5696 ± 0.0358` | `0.5000 ± 0.0000` | `0.6000 ± 0.0000` | `0.1144 → 0.0661` |
| `clip_concat` | Pre-Synth | `0.6846 ± 0.0073` | `0.4008 ± 0.0158` | `0.5988 ± 0.0074` | `0.4707 ± 0.0294` | `0.1129 → 0.0903` |
| `clip_concat` | `+train_synth` | `0.6863 ± 0.0047` | `0.3797 ± 0.0273` | `0.6285 ± 0.0023` | `0.4327 ± 0.0164` | `0.0943 → 0.0805` |
| `clip_interaction` | Pre-Synth | `0.6842 ± 0.0068` | `0.4093 ± 0.0060` | `0.5849 ± 0.0027` | `0.4800 ± 0.0099` | `0.1345 → 0.1002` |
| **`clip_interaction`** | **`+train_synth`** | **`0.6924 ± 0.0071`** | `0.3333 ± 0.0215` | **`0.6457 ± 0.0088`** | `0.4133 ± 0.0222` | `0.1422 → 0.1287` |
| `F_md0.35_ls0.05` | Pre-Synth | `0.6918 ± 0.0047` | `0.3586 ± 0.0215` | `0.6021 ± 0.0061` | `0.4740 ± 0.0220` | `0.1744 → 0.1387` |
| **`F_md0.35_ls0.05`** | **`+train_synth`** | `0.6909 ± 0.0075` | **`0.3291 ± 0.0000`** | `0.6436 ± 0.0087` | **`0.4113 ± 0.0210`** | **`0.1641 → 0.1460`** |

---

## 3. Estrechamiento del IC 95 % y Contrastes Holm-Bonferroni (`statistical_validation_synthetic.json`)

### 3.1 Ganancia de Potencia Estadística (Anchura del IC 95 % en `FPR Confounders @ TPR=0.60`)
| Modelo Reentrenado (`+train_synth`) | Ancho IC datos ($n=79$) | Ancho IC datos ($N=500$) | Factor Reducción | Ancho IC conjunto ($n=79$) | Ancho IC conjunto ($N=500$) | Factor Reducción |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `text_only_synth` | `0.2533` | `0.1386` | `1.83×` | `0.2822` | `0.1434` | `1.97×` |
| `clip_concat_synth` | `0.2152` | `0.1473` | `1.46×` | `0.2351` | `0.1578` | `1.49×` |
| `clip_interaction_synth` | `0.2110` | `0.1347` | `1.57×` | `0.2368` | `0.1507` | `1.57×` |
| `F_md0.35_ls0.05_synth` | `0.2110` | `0.1240` | **`1.70×`** | `0.2152` | `0.1438` | **`1.50×`** |

### 3.2 Contrastes Principales tras Bootstrap Conjunto (`datos + 3 semillas`, $B=2000$) y Holm-Bonferroni
| Benchmark y Familia | Hipótesis Contrastada | $\Delta$ | IC 95 % Conjunto | $p_{\text{datos}}$ | $p_{\text{joint}}$ | $p_{\text{Holm}}$ | $\text{FWER} < 0.05$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Humano ($n=79$, $m=4$) | **`F_md0.35_ls0.05_synth` vs `text_only_synth`** (`FPR@60`) | **`-0.2405`** | `[-0.3713, -0.0895]` | `0.0020` | `0.0030` | **`0.0120`** | **Sí (✓)** |
| Humano ($n=79$, $m=4$) | **`clip_interaction_synth` vs `text_only_synth`** (`FPR@60`) | **`-0.2363`** | `[-0.3662, -0.0754]` | `0.0020` | `0.0040` | **`0.0120`** | **Sí (✓)** |
| Sintético ($N=500$, $m=6$) | **`F_md0.35_ls0.05_synth` vs `text_only_synth`** (`FPR@60`) | **`-0.1887`** | `[-0.2759, -0.1014]` | `0.0010` | `0.0010` | **`0.0060`** | **Sí (✓)** |
| Sintético ($N=500$, $m=6$) | **`clip_interaction_synth` vs `text_only_synth`** (`FPR@60`) | **`-0.1867`** | `[-0.2758, -0.0981]` | `0.0010` | `0.0010` | **`0.0060`** | **Sí (✓)** |
| Sintético ($N=500$, $m=6$) | `F_md0.35_ls0.05_synth` vs `clip_concat_synth` (`FPR@60`) | `-0.0213` | `[-0.0893, +0.0444]` | `0.3388` | `0.5007` | `1.0000` | No |
| Sintético ($N=500$, $m=6$) | `F_md0.35_ls0.05_synth` vs `clip_interaction_synth` (`FPR@60`) | `-0.0020` | `[-0.0614, +0.0605]` | `0.9605` | `0.9805` | `1.0000` | No |
| Sintético ($N=500$, $m=4$) | `clip_interaction_synth` vs `pre` (`FPR@60`) | `-0.0667` | `[-0.1401, -0.0096]` | `0.0020` | `0.0250` | `0.1000` | Tendencia ($p_{\text{joint}}<0.05$) |
| Sintético ($N=500$, $m=4$) | `F_md0.35_ls0.05_synth` vs `pre` (`FPR@60`) | `-0.0627` | `[-0.1309, -0.0010]` | `0.0010` | `0.0490` | `0.1470` | Tendencia ($p_{\text{joint}}<0.05$) |
| **HITL Sintético ($N=500$, $m=8$)** | **`F_md0.35_ls0.05_synth`: Diagn. vs Clás. (`AURC Conf.`)** | **`-0.0181`** | `[-0.0321, -0.0059]` | `0.0010` | `0.0010` | **`0.0080`** | **Sí (✓)** |
| **HITL Sintético ($N=500$, $m=8$)** | **`F_md0.35_ls0.05_synth`: Diagn. vs Clás. (`FPR @ 90%`)** | **`-0.0600`** | `[-0.0847, -0.0295]` | `0.0010` | `0.0010` | **`0.0080`** | **Sí (✓)** |
| **HITL Sintético ($N=500$, $m=8$)** | **`F_md0.35_ls0.05_synth`: Diagn. vs Clás. (`FPR @ 80%`)** | **`-0.0728`** | `[-0.1439, -0.0152]` | `0.0010` | `0.0070` | **`0.0420`** | **Sí (✓)** |
| **HITL Sintético ($N=500$, $m=8$)** | **`F_md0.35_ls0.05_synth`: Diagn. vs Clás. (`FPR @ 70%`)** | **`-0.0657`** | `[-0.1371, -0.0117]` | `0.0010` | `0.0070` | **`0.0420`** | **Sí (✓)** |

---

## 4. Refactorización de Código (`src/`) e Inventario de Artefactos

* **Simplificación sin pérdida de funcionalidad (`−394` líneas eliminadas, `1526 → 1132` líneas):**
  * `src/evaluation/statistical_analysis.py` (`622 → 352` líneas): unificación de `run()` y `run_synthetic()` sobre una única función `evaluate_suite()` y constructores compartidos de familias Holm-Bonferroni (`_hitl_family`, `_model_family`).
  * `src/training/train_synthetic_confounders.py` (`295 → 195` líneas): reutiliza `load_unified_split`, `predict`, `mc_logits` y `eval_logits` desde `src/training/run_iterations.py`.
  * `src/data/generate_synthetic_confounders.py` (`224 → 160` líneas): elimina dependencias no usadas y comparte carga unificada.
* **JSONs rastreados en `results/metrics/` (los 5 originales verificados intactos + 2 nuevos):**
  * `ablation_full.json`, `selective_routing_eval.json`, `iterations_clip_interaction.json`, `final_candidate_eval.json`, `statistical_validation.json`, `synthetic_confounders_eval.json`, `statistical_validation_synthetic.json`.
* **Figuras vectoriales en `paper/figures/` (9 PDFs):** los 7 anteriores más `synthetic_ci_narrowing.pdf` y `risk_coverage_synthetic_stress.pdf`.
* **Cuaderno maestro ejecutado:** `notebooks/multimodal_safety_experiments.ipynb` (42 celdas, Fases 0–14, 0 errores).
