# RESEARCH_PROGRESS — Consolidación Científica, Confounders y HITL

Estado de cierre: **2026-12-03** | Hardware: **NVIDIA RTX 5060 Ti (16 GB VRAM, uso pico < 0.04 GB en CLIP)** | Entorno: **`aapi_vision`**.

---

## 1. Resumen Ejecutivo de Cierre

| # | Tesis / Hipótesis Auditada | Resultado Empírico (Sin *Leakage*) | Rigor Estadístico (Bootstrap Conjunto Datos+Semillas + Holm-Bonferroni) |
| :--- | :--- | :--- | :--- |
| 1 | **Impacto de seleccionar época en `dev` vs. `val` interna** | `clip_interaction` pasa de `AUROC = 0.7241` (selección en `dev`) a **`0.6842`** (selección limpia en `val` 85/15), empatando con `clip_concat` (`0.6846`). | $\Delta\text{AUROC}$ vs `clip_concat` $= -0.0004$, $p_{\text{joint}} = 0.94$ (empate). |
| 2 | **Valor real de la visión (`CLIP ≫ Texto`) en *Confounders*** | A recall igualado (`TPR = 0.60`), `FPR Confounders` cae de `0.5738` (`text_only`) a `0.4093` (`clip_interaction`) y **`0.3586`** (`F_md0.35_ls0.05`). | `F_md0.35_ls0.05` vs `text_only`: $\Delta = -0.2152$, IC 95 % conj. $[-0.3465, -0.0619]$, $p_{\text{joint}} = 0.006$, **$p_{\text{Holm}} = 0.036 < 0.05$ (✓ Significativo)**. |
| 3 | **Candidato confirmatorio (`modality_dropout=0.35 + label_smoothing=0.05`) vs. `clip_interaction` base** | Mejora medias en `AUROC` (`0.6842 → 0.6918`), `F1` (`0.5796 → 0.6339`, **3.5× menos SD inter-semilla**), `FPR@TPR60` (`0.4093 → 0.3586`) y `ECE` (`0.1072 → 0.0826`; `0.0634` con TS). | Aunque $p_{\text{datos}} = 0.001$ en F1, al propagar las 3 semillas + Holm-Bonferroni ($m=5$), **$p_{\text{joint}} \ge 0.206$, $p_{\text{Holm}} = 1.00$ (✗ Tendencia positiva no significativa sobre el baseline CLIP)**. |
| 4 | **Enrutamiento Diagnóstico vs. Clásico en HITL (Tesis central)** | Reduce `AURC Confounders` (`0.0283 → 0.0180` en baseline; `0.0319 → 0.0239` en candidato) y `FPR Confounders` en coberturas 90 %, 80 % y 70 %. | **8/8 contrastes significativos tras Bootstrap conjunto + Holm-Bonferroni** ($p_{\text{Holm}} = 0.0080$ en AURC y al 70 %; $p_{\text{Holm}} \in [0.028, 0.042]$ al 80 %–90 %). Sobrevive incluso en familia ómnibus ($m=14$, $p_{\text{Holm}} = 0.014$). |
| 5 | **Punto operativo HITL óptimo ($\lambda = 20$)** | `F_md0.35_ls0.05`: **85 % automatizado / 15 % revisión humana** (`clip_interaction`: **75 % / 25 %**). | Reducción neta de coste significativa bajo IC 95 % conjunto: `0.317 [0.065, 0.590]`, *lift* de cola `2.50× [1.34, 3.64]`. |

---

## 2. Corrección Metodológica de la Regla de Selección y Validación Confirmatoria

1. **Sustitución de la regla v1 por la regla v2 (invariante al punto de operación):**
   * La regla inicial v1 (`J = ΔF1 − ΔFPR(τ=0.5)`) seleccionó erróneamente `C2_aux0.40` debido a un leve desplazamiento conservador en $\tau=0.5$ (mientras que a `TPR = 0.60` era idéntico al baseline: `0.4093`).
   * En `src/training/run_iterations.py` se implementó la **regla v2**: (i) filtro primario sin fuga en validación interna (`val_auroc >= max_val_auroc - 0.002`, registrando `val_only_leader`: `C2_aux0.40` con `0.7995`, empatado en <0.0016 con el resto), seguido de (ii) minimización de `FPR Confounders @ TPR=0.60 + AURC Confounders (Diagnóstico)` en modo canónico `raw`. Bajo v2, el ganador exploratorio pasa a ser **`B3_md0.35`** (`0.3771` frente a `0.4273` del baseline).
2. **Evaluación confirmatoria limpia (`results/metrics/final_candidate_eval.json`):**
   * Se entrenó una única configuración combinada pre-especificada (**`F_md0.35_ls0.05`**: `modality_dropout=0.35 + label_smoothing=0.05`) en las 3 semillas (`42, 1024, 2026`), sin reutilizar `dev` para elegir época (`best_epochs = [4, 3, 3]`, `val_auroc = 0.7983 ± 0.0014`).

---

## 3. Tabla Comparativa Completa (Protocolo Sin *Leakage*, 3 Semillas, Modo `raw`)

| Variante | Val AUROC (interna) | Dev AUROC ($\mu \pm \sigma$) | F1 ($\tau=0.5$) | FPR Conf. ($\tau=0.5$) | FPR Conf. @ TPR=0.60 ($\downarrow$) | ECE ($\downarrow$) | AURC Conf. Clás → Diag ($\downarrow$) | Rol / Veredicto |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `text_only` | `0.7587` | `0.6249 ± 0.0025` | `0.4529 ± 0.1166` | `0.3122` | `0.5738 ± 0.0119` | `0.1165` | `0.0192 → 0.0095` | Baseline unimodal léxico |
| `clip_concat` | `0.8008` | `0.6846 ± 0.0073` | `0.5598 ± 0.0334` | `0.3122` | `0.4008 ± 0.0158` | `0.1302` | `0.0252 → 0.0187` | Baseline CLIP tardío |
| `clip_hadamard` | `0.8025` | `0.6780 ± 0.0033` | `0.6104 ± 0.0222` | `0.3882` | `0.4093 ± 0.0119` | `0.1038` | `0.0305 → 0.0227` | Baseline CLIP bilineal |
| **`clip_interaction`** | `0.7988` | `0.6842 ± 0.0068` | `0.5796 ± 0.0573` | `0.3460` | `0.4093 ± 0.0060` | `0.1072` | `0.0283 → 0.0180` | **Baseline referencia** |
| `B1_ls0.05` | `0.7979` | `0.6835 ± 0.0062` | `0.5822 ± 0.0601` | `0.3502` | `0.4093 ± 0.0119` | `0.0909` | `0.0285 → 0.0182` | Mejora calibración (`ECE`) |
| `B2_md0.20` | `0.7994` | `0.6859 ± 0.0057` | `0.5772 ± 0.0630` | `0.3586` | `0.3924 ± 0.0060` | `0.1048` | `0.0278 → 0.0176` | Neutro |
| `B3_md0.35` | `0.7982` | `0.6915 ± 0.0044` | `0.6258 ± 0.0108` | `0.3713` | `0.3544 ± 0.0207` | `0.0993` | `0.0300 → 0.0227` | Ganador exploratorio (regla v2) |
| `C1_aux0.10` | `0.7980` | `0.6844 ± 0.0063` | `0.5783 ± 0.0592` | `0.3544` | `0.4008 ± 0.0060` | `0.1098` | `0.0279 → 0.0184` | Neutro |
| `C2_aux0.40` | `0.7995` | `0.6840 ± 0.0068` | `0.5760 ± 0.0575` | `0.3249` | `0.4093 ± 0.0119` | `0.1037` | `0.0261 → 0.0170` | Descartado por regla v2 (ruido en $\tau=0.5$) |
| `C3_wd0.05` | `0.7987` | `0.6841 ± 0.0068` | `0.5821 ± 0.0578` | `0.3376` | `0.4135 ± 0.0158` | `0.1104` | `0.0281 → 0.0178` | Neutro |
| **`F_md0.35_ls0.05`** | `0.7983` | **`0.6918 ± 0.0047`** | **`0.6339 ± 0.0164`** | `0.3882` | **`0.3586 ± 0.0215`** | **`0.0826`** (`0.0634` TS) | `0.0319 → 0.0239` | **Confirmatorio combinado** |

---

## 4. Validación Estadística: Bootstrap Conjunto (Datos + Semillas) y Holm-Bonferroni

Implementado en `src/evaluation/statistical_analysis.py` (`results/metrics/statistical_validation.json`, $B = 2000$ réplicas estratificadas por `label × confounder` combinadas con remuestreo multinomial de $S = 3$ semillas corregido por $\sqrt{S/(S-1)}$).

### 4.1 Familia Confirmatoria: `F_md0.35_ls0.05` vs. `clip_interaction` ($m = 5$)
| Métrica | $\Delta$ | IC 95 % Conjunto | $p_{\text{datos}}$ | $p_{\text{conjunto}}$ | $p_{\text{Holm}}$ | $\text{FWER} < 0.05$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `AUROC` | `+0.0076` | `[-0.0127, +0.0302]` | `0.2709` | `0.5087` | `1.0000` | No |
| `F1` ($\tau=0.5$) | `+0.0543` | `[-0.0360, +0.1400]` | `0.0010` | `0.2439` | `1.0000` | No (alta varianza semilla en base) |
| `FPR Confounders @ TPR=0.60` | `-0.0506` | `[-0.1398, +0.0320]` | `0.0650` | `0.2059` | `1.0000` | No |
| `ECE` | `-0.0246` | `[-0.0693, +0.0279]` | `0.0510` | `0.3648` | `1.0000` | No |
| `AURC Confounders (Diag.)` | `+0.0058` | `[-0.0038, +0.0158]` | `0.0010` | `0.2259` | `1.0000` | No |

### 4.2 Familia de Modelos en *Confounders* (`FPR @ TPR=0.60`, $m = 6$)
| Contraste | $\Delta$ | IC 95 % Conjunto | $p_{\text{datos}}$ | $p_{\text{conjunto}}$ | $p_{\text{Holm}}$ | $\text{FWER} < 0.05$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`F_md0.35_ls0.05` vs `text_only`** | **`-0.2152`** | **`[-0.3465, -0.0619]`** | **`0.0020`** | **`0.0060`** | **`0.0360`** | **Sí (✓)** |
| `clip_interaction` vs `text_only` | `-0.1646` | `[-0.2940, -0.0210]` | `0.0120` | `0.0220` | `0.1100` | Tendencia ($p_{\text{joint}}<0.05$, no tras $m=6$) |
| `F_md0.35_ls0.05` vs `clip_interaction` | `-0.0506` | `[-0.1398, +0.0320]` | `0.0650` | `0.2059` | `0.8236` | No |
| `F_md0.35_ls0.05` vs `clip_concat` | `-0.0422` | `[-0.1178, +0.0348]` | `0.1279` | `0.2909` | `0.8727` | No |
| `clip_interaction` vs `clip_concat` | `+0.0084` | `[-0.0615, +0.0822]` | `0.6917` | `0.7676` | `1.0000` | No |
| `clip_interaction` vs `clip_hadamard` | `+0.0000` | `[-0.0793, +0.0699]` | `0.8746` | `0.8996` | `1.0000` | No |

### 4.3 Familia HITL: Enrutamiento Diagnóstico vs. Clásico ($m = 8$)
| Modelo y Punto Operativo | $\Delta$ (Diag − Clás) | IC 95 % Conjunto | $p_{\text{conjunto}}$ | $p_{\text{Holm}}$ ($m=8$) | $p_{\text{Holm}}$ Ómnibus ($m=14$) | $\text{FWER} < 0.05$ ($m=8$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`clip_interaction` — AURC Confounders** | **`-0.0103`** | **`[-0.0167, -0.0045]`** | **`0.0010`** | **`0.0080`** | **`0.0140`** | **Sí (✓)** |
| `clip_interaction` — FPR Conf. @ 90 % cob. | `-0.0688` | `[-0.1408, -0.0037]` | `0.0380` | **`0.0420`** | `0.1900` | **Sí (✓)** |
| `clip_interaction` — FPR Conf. @ 80 % cob. | `-0.0977` | `[-0.1980, -0.0204]` | `0.0210` | **`0.0420`** | `0.1470` | **Sí (✓)** |
| **`clip_interaction` — FPR Conf. @ 70 % cob.** | **`-0.1440`** | **`[-0.2421, -0.0452]`** | **`0.0020`** | **`0.0100`** | **`0.0220`** | **Sí (✓)** |
| **`F_md0.35_ls0.05` — AURC Confounders** | **`-0.0081`** | **`[-0.0133, -0.0034]`** | **`0.0010`** | **`0.0080`** | **`0.0140`** | **Sí (✓)** |
| `F_md0.35_ls0.05` — FPR Conf. @ 90 % cob. | `-0.0766` | `[-0.1274, -0.0287]` | `0.0070` | **`0.0280`** | `0.0630` | **Sí (✓)** |
| `F_md0.35_ls0.05` — FPR Conf. @ 80 % cob. | `-0.0969` | `[-0.1782, -0.0263]` | `0.0080` | **`0.0280`** | `0.0640` | **Sí (✓)** |
| **`F_md0.35_ls0.05` — FPR Conf. @ 70 % cob.** | **`-0.1002`** | **`[-0.1743, -0.0421]`** | **`0.0010`** | **`0.0080`** | **`0.0140`** | **Sí (✓)** |

---

## 5. Inventario de Artefactos y Trazabilidad

* **Métricas JSON rastreadas en `results/metrics/`:**
  * `ablation_full.json` y `selective_routing_eval.json` *(intactos, verificados byte a byte contra respaldo)*.
  * `iterations_clip_interaction.json` *(10 variantes + regla de selección v2)*.
  * `final_candidate_eval.json` *(evaluación confirmatoria de `F_md0.35_ls0.05` en 3 semillas)*.
  * `statistical_validation.json` *(Bootstrap de datos y conjunto datos+semillas, McNemar, Holm-Bonferroni y curvas HITL)*.
* **Figuras sincronizadas:**
  * Vectoriales para LaTeX en `paper/figures/`: `confounder_example.pdf`, `ablation_comparison.pdf`, `risk_coverage_clip_interaction.pdf`, `calibration_clip_interaction.pdf`, `fpr_confounders_ci.pdf`, `risk_coverage_ci.pdf`, `hitl_operating_point.pdf`.
  * Raster en `results/figures/`: `calibration_clip_interaction.png`, `fpr_confounders_ci.png`, `risk_coverage_ci.png`, `hitl_operating_point.png`.
* **Notebook maestro:** `notebooks/multimodal_safety_experiments.ipynb` *(36 celdas, Fases 0–13 ejecutadas de principio a fin con 0 errores)*.
* **Respaldos de seguridad (ignorados por Git):** `.backup_agent/pre_closure/`, `.backup_agent/pre_iter_hitl/`, `.backup_agent/pre_resume_20261202/`.
