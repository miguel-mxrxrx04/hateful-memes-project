# Multimodal Hate Speech Detection, Counterfactual Shortcut Audit & Diagnostic HITL Routing

Proyecto de investigación aplicada y auditoría estadística (6 créditos ECTS) sobre el **aprendizaje de atajos unimodales (*Text Dominance / Modality Collapse*)**, el **enriquecimiento contrafactual sintético sin *data leakage*** y la **clasificación selectiva *Human-in-the-Loop* (HITL)** sobre el dataset **Hateful Memes** de Meta AI, ejecutado bajo presupuesto realista de cómputo (RTX 5060 Ti 16 GB VRAM, tensores `fp16` en `memmap`, pico < 0.04 GB VRAM en CLIP).

Dataset original para reproducibilidad: https://www.kaggle.com/datasets/parthplc/facebook-hateful-meme-dataset

---

## Hallazgos Científicos Principales

1. **Corrección del sesgo por selección de época en `dev` (`0.7241` $\rightarrow$ `0.6842`):**
   * En la ablación exploratoria inicial de 8 arquitecturas (`results/metrics/ablation_full.json`), elegir la época óptima sobre `dev` inflaba `clip_interaction` a `AUROC = 0.7241 ± 0.0018`. Bajo un **protocolo estricto sin fuga** (partición estratificada `85/15` de `train` para seleccionar época y temperatura $T$, reporte ciego en `dev`), `clip_interaction` obtiene `0.6842` (`+0.0593` sobre `text_only`, $p = 0.009$).
2. **Enriquecimiento Contrafactual Sintético Disjunto (`train_synth` + `dev_synth_stress` $N=500$):**
   * Al reentrenar con `800` *benign confounders* sintéticos disjuntos generados exclusivamente desde `train_85` (cero solapamiento con `val_15` ni `dev`), **`clip_interaction` mejora el `AUROC` humano oficial (`0.6842` $\rightarrow$ `0.6924`, `+0.0082`) y recorta `FPR Confounders @ TPR=0.60` humano en `−7.60 pp` (`0.4093` $\rightarrow$ `0.3333`)**, mientras **`F_md0.35_ls0.05` alcanza `0.3291` humano y `0.4113` en el banco ampliado ($N=500$)** frente al techo estructural de `text_only` (`AUROC = 0.5000`, `FPR@60 = 0.6000`).
   * Ampliar el banco contrafactual de $n=79$ humanos a $N=500$ sintéticos estrecha la anchura del IC 95 % entre **`1.46×` y `1.97×`**, confirmando con Holm-Bonferroni la reducción de falsos positivos frente a `text_only` tanto en humanos ($p_{\text{Holm}} = 0.0120$) como en estrés sintético ($p_{\text{Holm}} = 0.0060$; $p_{\text{Holm}} = 0.0140$ en familia ómnibus $m=14$).
3. **Tesis central blindada — Enrutamiento Diagnóstico HITL ($p_{\text{Holm}} \le 0.0420$):**
   * El `SelectiveSafetyRouter` ($\sigma^2_{\text{MC}} + \Delta_{\text{vis}}$) supera al enrutamiento clásico en **`8/8` contrastes** en el benchmark humano oficial ($p_{\text{Holm}} \in [0.0080, 0.0420]$) y, tras el reentrenamiento contrafactual sobre el banco ampliado $N=500$, **`F_md0.35_ls0.05_synth` es el único modelo que sobrevive en `4/4` contrastes HITL tras Holm-Bonferroni** (`AURC Conf.`: `0.1641` $\rightarrow$ `0.1460`, $p_{\text{Holm}} = 0.0080$; coberturas 90 %–70 %: $p_{\text{Holm}} \in [0.0080, 0.0420]$) gracias a su menor varianza de calibración entre semillas.
4. **Punto operativo HITL recomendado ($\lambda = 20$):**
   * Automatizar entre el **75 % y el 85 %** del tráfico (15 %–25 % de moderación humana) logra un *lift* de cola de **`2.23×–2.50×`** y un ahorro neto de coste significativo bajo IC 95 % conjunto.

| Modelo (protocolo limpio sin fuga, 3 semillas) | Human `AUROC` ($n=500$) | Human `FPR@TPR60` ($n=79$) | Stress `AUROC` ($N=750$) | Stress `FPR@TPR60` ($N=500$) | Stress `AURC Conf.` Clás. $\rightarrow$ Diag. |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `text_only` (Pre / `+train_synth`) | `0.6249` / `0.6224` | `0.5738` / `0.5696` | `0.5000` / `0.5000` | `0.6000` / `0.6000` | `0.1144 → 0.0661` |
| `clip_concat` (Pre / `+train_synth`) | `0.6846` / `0.6863` | `0.4008` / `0.3797` | `0.5988` / `0.6285` | `0.4707` / `0.4327` | `0.0943 → 0.0805` |
| `clip_interaction` (Pre / `+train_synth`) | `0.6842` / **`0.6924`** | `0.4093` / `0.3333` | `0.5849` / **`0.6457`** | `0.4800` / `0.4133` | `0.1422 → 0.1287` ($p_{\text{Holm}}=0.093$) |
| **`F_md0.35_ls0.05`** (Pre / `+train_synth`) | `0.6918` / `0.6909` | `0.3586` / **`0.3291`** | `0.6021` / `0.6436` | `0.4740` / **`0.4113`** | **`0.1641 → 0.1460`** ($p_{\text{Holm}}=0.008$) |

---

## Justificación Sintética de Decisiones (Memoria 6 ECTS)

* **Arquitecturas:** Se enfrentan *backbones* desacoplados (`ResNet-50 + CoordConv2d + DistilBERT`: `concat`, `hadamard`, `cross_attn`) con espacio contrastivo `CLIP` (`clip_concat`, `clip_hadamard`, `clip_interaction` con $[\mathbf{v}\,\|\,\mathbf{t}\,\|\,\mathbf{v}\odot\mathbf{t}\,\|\,|\mathbf{v}-\mathbf{t}|]$) para aislar si el atajo léxico nace de la fusión o de la falta de alineamiento previo.
* **Métricas y Regla v2:** `AUROC` y `FPR@0.5` son engañosos ante cambios de sensibilidad; por ello evaluamos `FPR Confounders @ TPR=0.60`, `ECE`, `AURC` y reemplazamos la regla v1 por v2 (`val_auroc` interna + `FPR@TPR60 + AURC_conf`).
* **Regularización y Contrafactuales:** *Modality Dropout* (`0.35`), *Label Smoothing* (`0.05`), *Temperature Scaling* (sin desplazamiento de umbral F1) y `train_synth` (800 pares disjuntos) mitigan el colapso textual y estabilizan la varianza inter-semilla que requiere el enrutador HITL.

---

## Reproducción Rápida en 4 Comandos

Ejecutar desde la raíz del proyecto usando `./.venv/bin/python`:

```bash
# 1) Generación de contrafactuales sintéticos disjuntos sin fuga (train_synth=800, dev_synth_stress=500)
PYTHONPATH=. ./.venv/bin/python src/data/generate_synthetic_confounders.py

# 2) Entrenamiento base sin fuga + reentrenamiento contrafactual limpio (3 semillas, AMP, batch_size=128)
PYTHONPATH=. ./.venv/bin/python src/training/train_synthetic_confounders.py

# 3) Validación estadística completa (Bootstrap conjunto datos+semillas B=2000 + Holm-Bonferroni)
PYTHONPATH=. ./.venv/bin/python src/evaluation/statistical_analysis.py --synthetic

# 4) Ejecución íntegra del cuaderno maestro (42 celdas, Fases 0–14) y compilación del paper LaTeX
./.venv/bin/python -m nbconvert --to notebook --execute --inplace notebooks/multimodal_safety_experiments.ipynb && (cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex)
```

---

## Estructura del Repositorio

```text
├── data/
│   ├── raw/                        # Metadatos JSONL e imágenes (ignorados en Git)
│   ├── features/                   # Embeddings offline fp16 ResNet/DistilBERT/CLIP (ignorados en Git)
│   └── processed/                  # dev_confounders.json, train_synthetic_confounders.npz, dev_synth_stress.npz
├── models/weights/                 # Checkpoints *_best.pt y *_synth_best.pt (ignorados en Git)
├── notebooks/
│   └── multimodal_safety_experiments.ipynb  # Cuaderno maestro ejecutado (42 celdas, Fases 0–14)
├── paper/
│   ├── main.tex, references.bib, main.pdf   # Artículo IEEEtran compilado (9 figuras vectoriales)
│   └── figures/                             # PDFs vectoriales sincronizados con los JSON
├── results/
│   ├── figures/                    # Gráficas PNG de auditoría (ignoradas en Git, duplicadas en PDF)
│   └── metrics/                    # 7 JSON finales rastreados para reproducibilidad
├── src/
│   ├── data/                       # Extracción offline y generación contrafactual sintética disjunta
│   ├── evaluation/                 # Enrutamiento selectivo, utilidades HITL y análisis estadístico unificado
│   ├── models/                     # MultimodalFusionZoo (8 arquitecturas)
│   ├── training/                   # Entrenamiento multi-semilla (exploratorio, sin fuga y contrafactual)
│   └── utils/                      # SelectiveSafetyRouter y motor Grad-CAM determinista
├── explicacion_proyecto.md         # Arquitectura técnica y justificación integral 6 ECTS
└── RESEARCH_PROGRESS.md            # Bitácora científica ejecutiva con tablas y tests Holm-Bonferroni
```
