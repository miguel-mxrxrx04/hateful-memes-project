# Multimodal Hate Speech Detection, Shortcut Audit & Diagnostic HITL Routing

Investigación empírica y auditoría estadística del **aprendizaje de atajos unimodales (*Text Dominance / Modality Collapse*)** y de la **predicción selectiva *Human-in-the-Loop* (HITL)** sobre el dataset **Hateful Memes** de Meta AI, diseñada bajo restricciones de baja latencia y memoria contenida (RTX 5060 Ti 16 GB VRAM, tensores `fp16` cacheados en `memmap`).

Dataset original para reproducibilidad: https://www.kaggle.com/datasets/parthplc/facebook-hateful-meme-dataset

---

## Hallazgos Científicos Principales

1. **Corrección del sesgo de selección en `dev` (`0.7241` vs. `0.6842`):**
   * En el estudio exploratorio de 8 arquitecturas (`results/metrics/ablation_full.json`), seleccionar la época óptima sobre `dev` sitúa a `clip_interaction` en `AUROC = 0.7241 ± 0.0018` (`FPR Confounders = 0.2321`).
   * Bajo un **protocolo estricto sin *leakage*** (partición interna estratificada 85/15 de `train` para elegir época, temperatura $T$ y umbral $\tau$, reservando `dev` exclusivamente para evaluación ciega), el `AUROC` real de `clip_interaction` es **`0.6842`** (`+0.0593` sobre `text_only`, $p=0.009$), empatando estadísticamente con `clip_concat` (`0.6846`) y `clip_hadamard` (`0.6780`).
2. **Mitigación de falsos positivos en *Benign Confounders* a recall igualado:**
   * A igual sensibilidad (`TPR = 0.60`), las representaciones multimodales CLIP reducen drásticamente los falsos positivos frente a `text_only` (`0.5738` → `0.4093` en `clip_interaction`; **`0.3586`** en el candidato confirmatorio `modality_dropout=0.35 + label_smoothing=0.05`, con **$p_{\text{Holm}} = 0.036 < 0.05$** frente a `text_only` bajo Bootstrap conjunto datos+semillas).
3. **Tesis central validada — Enrutamiento Diagnóstico HITL ($p = 0.001$, $p_{\text{Holm}} = 0.008$):**
   * El `SelectiveSafetyRouter` (que combina incertidumbre epistémica MC-Dropout y sensibilidad contrafactual visual $\Delta_{\text{vis}}$ al anular la imagen) supera al enrutamiento clásico por confianza escalar en **los 8 de 8 contrastes evaluados** tras **Bootstrap conjunto (datos + 3 semillas, $B=2000$) y corrección de Holm-Bonferroni ($\text{FWER} < 0.05$)**: reduce el `AURC Confounders` de `0.0283 → 0.0180` ($p_{\text{joint}}=0.001, p_{\text{Holm}}=0.008$) y recorta el `FPR Confounders` al 70 %–90 % de automatización hasta en `−14.4 pp`.
4. **Punto operativo HITL recomendado ($\lambda = 20$):**
   * Automatizar entre el **75 % y el 85 % del tráfico** (derivando el 15 %–25 % restante a moderación humana) logra un *lift* de cola de **`2.2×–2.5×`** sobre el azar y una reducción neta de coste estadísticamente significativa bajo IC 95 % conjunto.

| Modelo (protocolo limpio sin *leakage*, 3 semillas) | AUROC (`dev`) | F1 ($\tau=0.5$) | FPR Conf. @ TPR=0.60 ($\downarrow$) | ECE ($\downarrow$) | AURC Conf. Clásico → Diagnóstico ($\downarrow$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `text_only` (DistilBERT) | `0.6249` | `0.4529` | `0.5738` | `0.1165` | `0.0192 → 0.0095` |
| `clip_concat` | `0.6846` | `0.5598` | `0.4008` | `0.1302` | `0.0252 → 0.0187` |
| `clip_hadamard` | `0.6780` | `0.6104` | `0.4093` | `0.1038` | `0.0305 → 0.0227` |
| `clip_interaction` (baseline) | `0.6842` | `0.5796` | `0.4093` | `0.1072` | `0.0283 → 0.0180` ($p_{\text{Holm}}=0.008$) |
| **`clip_interaction` (`md=0.35 + ls=0.05`, confirmatorio)** | **`0.6918`** | **`0.6339`** | **`0.3586`** | **`0.0826`** (`0.0634` TS) | **`0.0319 → 0.0239`** ($p_{\text{Holm}}=0.008$) |

---

## Reproducción Rápida en 3 Comandos

Ejecutar desde la raíz del repositorio usando el entorno Conda `aapi_vision`:

```bash
# 1) Entrenamiento sin leakage (baselines + iteraciones + candidato confirmatorio, 3 semillas, AMP)
PYTHONPATH=. /home/miguelspc/miniconda3/envs/aapi_vision/bin/python src/training/run_iterations.py --variants text_only clip_concat clip_hadamard clip_interaction B1_ls0.05 B2_md0.20 B3_md0.35 C1_aux0.10 C2_aux0.40 C3_wd0.05 && PYTHONPATH=. /home/miguelspc/miniconda3/envs/aapi_vision/bin/python src/training/run_iterations.py --variants F_md0.35_ls0.05 --out results/metrics/final_candidate_eval.json

# 2) Validación estadística rigurosa (Bootstrap conjunto datos+semillas B=2000, McNemar, Holm-Bonferroni y HITL)
PYTHONPATH=. /home/miguelspc/miniconda3/envs/aapi_vision/bin/python src/evaluation/statistical_analysis.py

# 3) Ejecución íntegra del cuaderno maestro y exportación de figuras PNG + PDF vectoriales
PYTHONPATH=. MPLBACKEND=Agg /home/miguelspc/miniconda3/envs/aapi_vision/bin/python -m nbconvert --to notebook --execute --inplace notebooks/multimodal_safety_experiments.ipynb
```

*(Opcional: para reproducir la ablación exploratoria original de las 8 arquitecturas del Fusion Zoo y su evaluación selectiva, ejecutar `src/training/run_experiments.py` y `src/evaluation/evaluate_selective.py`).*

---

## Estructura del Repositorio

```text
├── data/
│   ├── raw/                        # Metadatos JSONL e imágenes (ignorados en Git)
│   ├── features/                   # Embeddings offline fp16 ResNet/DistilBERT/CLIP (ignorados en Git)
│   └── processed/                  # Índices contrafactuales dev_confounders.json y caché memmap
├── models/weights/                 # Checkpoints entrenados *.pt (ignorados en Git)
├── notebooks/
│   └── multimodal_safety_experiments.ipynb  # Cuaderno reproducible ejecutado (Fases 0–13)
├── paper/figures/                  # Figuras vectoriales (.pdf) listas para manuscrito LaTeX/IEEE
├── results/
│   ├── figures/                    # Gráficas de calibración, IC 95% y curvas Risk-Coverage (.png)
│   └── metrics/                    # Métricas reproducibles en JSON (ablación, iteraciones, validación estadística)
├── src/
│   ├── api/                        # Servicio REST trazable de moderación HITL
│   ├── data/                       # Extracción offline de características multimodales
│   ├── evaluation/                 # Enrutamiento selectivo, utilidades HITL y análisis estadístico
│   ├── models/                     # MultimodalFusionZoo (8 arquitecturas: clásicas y CLIP)
│   ├── training/                   # Entrenamiento multi-semilla (exploratorio y protocolo sin leakage)
│   └── utils/                      # SelectiveSafetyRouter y motor determinista Grad-CAM
├── tests/                          # Suite de pruebas unitarias de seguridad y memoria
├── explicacion_proyecto.md         # Arquitectura técnica detallada y bitácora de ingeniería
└── RESEARCH_PROGRESS.md            # Informe ejecutivo de iteraciones, tests estadísticos y cierre
```
