# Mapa de Archivos y Arquitectura del Repositorio (`hateful-memes-project`)

Guía estructurada archivo por archivo de todo el proyecto, explicando el propósito de cada módulo, las decisiones de ingeniería implementadas (`requires_grad_(False)`, `fp16`, `np.memmap`, barreras anti-fuga, AMP, validación estadística) y cómo se conecta el flujo de principio a fin.

---

## 1. Flujo General de Datos y Dependencias

```text
data/raw/{train,dev,test}.jsonl + img/
   │
   ▼  src/data/extract_all_features.py     (Congela ResNet-50, DistilBERT, CLIP -> fp16 + dev_confounders.json)
data/features/*_{resnet,distilbert,clip_img,clip_txt}.pt
   │
   ├─► src/training/run_experiments.py     (LazyMultimodalDataset + np.memmap -> 8 arquitecturas -> ablation_full.json)
   │      └─► src/evaluation/evaluate_selective.py  (SelectiveSafetyRouter -> selective_routing_eval.json)
   │
   ├─► src/training/run_iterations.py      (Protocolo leak-free 85/15 -> iterations_clip_interaction.json + final_candidate_eval.json)
   │      └─► src/evaluation/statistical_analysis.py (Bootstrap conjunto + Holm-Bonferroni -> statistical_validation.json)
   │
   └─► src/data/generate_synthetic_confounders.py   (train_synth=800 & dev_synth_stress=500 disjuntos, sin fuga)
          └─► src/training/train_synthetic_confounders.py (Reentrenamiento 3 semillas -> synthetic_confounders_eval.json)
                 └─► src/evaluation/statistical_analysis.py --synthetic (statistical_validation_synthetic.json)
                        │
                        ▼
notebooks/multimodal_safety_experiments.ipynb  ──► results/figures/ & paper/figures/*.pdf
                                                      │
                                                      ▼
paper/main.tex (IEEE) & paper/presentation.tex (Beamer 16:9) ──► paper/main.pdf & paper/presentation.pdf
```

---

## 2. Archivos en la Raíz del Proyecto

| Archivo | Rol y contenido |
| :--- | :--- |
| [README.md](file:///home/miguelspc/Escritorio/hateful-memes-project/README.md) | Portada técnica del repositorio: arquitectura, tabla resumen de resultados verificados sin fuga y guía de reproducción rápida. |
| [RESEARCH_PROGRESS.md](file:///home/miguelspc/Escritorio/hateful-memes-project/RESEARCH_PROGRESS.md) | Bitácora científica trazable de todas las fases iterativas (desde la ablación inicial con fuga en `dev` hasta la validación estadística ampliada tras Holm-Bonferroni). |
| [explicacion_proyecto.md](file:///home/miguelspc/Escritorio/hateful-memes-project/explicacion_proyecto.md) | Memoria explicativa didáctica con la evolución completa del proyecto y las decisiones de diseño. |
| [GUION_DEFENSA_COMPLETO.md](file:///home/miguelspc/Escritorio/hateful-memes-project/GUION_DEFENSA_COMPLETO.md) | Guion cronometrado de 15 minutos sincronizado con las 19 diapositivas, glosario teórico-matemático y banco de 12 preguntas de tribunal. |
| [MAPA_ARCHIVOS_PROYECTO.md](file:///home/miguelspc/Escritorio/hateful-memes-project/MAPA_ARCHIVOS_PROYECTO.md) | Este documento: inventario técnico archivo por archivo. |
| [intent.md](file:///home/miguelspc/Escritorio/hateful-memes-project/intent.md) | Planteamiento inicial de objetivos e hipótesis de partida del proyecto. |
| [.gitignore](file:///home/miguelspc/Escritorio/hateful-memes-project/.gitignore) | Ignora datasets crudos (`data/raw/`), cachés pesadas (`data/features/`, `mmap_cache/`), respaldos internos (`.backup_agent/`) y artefactos temporales de LaTeX, manteniendo rastreados los JSON de métricas y las figuras vectoriales de `paper/figures/`. |

---

## 3. Código Fuente (`src/`)

### 3.1. Extracción y Generación de Datos (`src/data/` y `src/extract_text.py`)

- **[src/data/extract_all_features.py](file:///home/miguelspc/Escritorio/hateful-memes-project/src/data/extract_all_features.py)** — *Extractor multimodal offline principal.*
  - **Ingeniería clave:** carga `DistilBertModel` (`768`), `ResNet-50` truncada hasta `layer4` (`2048×7×7` espacial, sin colapsar topología) y `CLIPModel` (`openai/clip-vit-base-patch32`, `512` visual + `512` textual); congela explícitamente todos los pesos mediante `backbone.requires_grad_(False)` + `.eval()` y ejecuta bajo `torch.no_grad()` + `torch.amp.autocast("cuda")`, guardando tensores en **media precisión (`fp16`, `.half().cpu()`)**.
  - Aísla además los índices de pares mínimos contrafactuales reales de `dev.jsonl` en `data/processed/dev_confounders.json` (`159` muestras contrafactuales, de las cuales `79` son *benign confounders* `y = 0`).
- **[src/data/generate_synthetic_confounders.py](file:///home/miguelspc/Escritorio/hateful-memes-project/src/data/generate_synthetic_confounders.py)** — *Generador determinista de pares contrafactuales sintéticos sin fuga.*
  - **Barrera anti-fuga formal:** replica el split estratificado `85/15` (`random_state=0`) de `train.jsonl`, construye el conjunto prohibido `forbidden = textos(val_15) ∪ textos(dev)` (eliminando los `103` textos compartidos de fábrica entre `train` y `dev`) y genera `train_synthetic_confounders.npz` (`800` pares `y = 0`) exclusivamente desde `train_85`.
  - **Emparejamiento controlado:** exige disimilitud visual $\cos(\hat{\mathbf{e}}_{V,\text{neg}}, \hat{\mathbf{e}}_{V,\text{pos}}) < 0.45$ y balancea `50 %` pares ortogonales y `50 %` de superficie plausible (banda de cuantiles `[0.45, 0.85]` de $\cos(\hat{\mathbf{e}}_V, \hat{\mathbf{e}}_T)$).
  - Construye por separado `dev_synth_stress.npz` (`500` *benign confounders* sintéticos de `dev` + `250` positivos reales = `750` muestras) con `assert` explícitos de aislamiento y preservando intacto `dev_human_79`.
- **[src/data/dataset.py](file:///home/miguelspc/Escritorio/hateful-memes-project/src/data/dataset.py)** — *Dataset PyTorch base (`HatefulMemesDataset`).*
  - Prototipo inicial de lectura de imágenes en streaming con banderas `zero_image` y `zero_text` para pruebas de ablación causal; el entrenamiento principal emplea `LazyMultimodalDataset` (`memmap`) en `src/training/run_experiments.py`.
- **[src/extract_text.py](file:///home/miguelspc/Escritorio/hateful-memes-project/src/extract_text.py)** — *Prototipo inicial de extracción textual congelada con DistilBERT (`fp16`).* Superado en producción por `extract_all_features.py`.

### 3.2. Arquitecturas Multimodales (`src/models/`)

- **[src/models/fusion_zoo.py](file:///home/miguelspc/Escritorio/hateful-memes-project/src/models/fusion_zoo.py)** — *Catálogo completo de 8 arquitecturas (`MultimodalFusionZoo`) y `CoordConv2d`.*
  - **`CoordConv2d`:** añade mallas normalizadas $(x, y) \in [-1, 1]^2$ al mapa espacial $2048\times 7\times 7$ de ResNet-50 antes de proyectarlo a $d=256$, preservando información posicional para `cross_attn` y Grad-CAM.
  - **Proyección simétrica $d=256$:** `Linear + LayerNorm + GELU` en ambas ramas de CLIP (`proj_clip_img`, `proj_clip_txt`) y en DistilBERT, igualando escalas antes de la fusión.
  - **8 arquitecturas (`SUPPORTED_ARCHS`):** `text_only`, `image_only`, `concat`, `hadamard`, `cross_attn` (atención cruzada de 8 cabezas sobre 49 *tokens* espaciales) sobre ResNet+BERT; y `clip_concat` ($\mathbb{R}^{2d}$), `clip_hadamard` ($\mathbb{R}^{3d}$, estilo *Hate-CLIPper*) y `clip_interaction` ($\mathbb{R}^{4d}$: $[\mathbf{v}\,\|\,\mathbf{t}\,\|\,(\mathbf{v}\odot\mathbf{t})\,\|\,|\mathbf{v}-\mathbf{t}|]$) sobre CLIP.
  - **Regularización integrada:** *Modality Dropout* textual solo en `self.training` (`torch.bernoulli(1 - p_md)`) y cabezas auxiliares `aux_text` / `aux_img` para la pérdida multi-tarea.

### 3.3. Entrenamiento y Experimentación (`src/training/`)

- **[src/training/run_experiments.py](file:///home/miguelspc/Escritorio/hateful-memes-project/src/training/run_experiments.py)** — *Motor de ablación inicial del Fusion Zoo + infraestructura `memmap`.*
  - **`LazyMultimodalDataset`:** compacta automáticamente los `.pt` individuales en ficheros `.npy` contiguos en `data/processed/mmap_cache/` mediante `np.lib.format.open_memmap(..., dtype=np.float16)` y los abre en lectura diferida (`mmap_mode="r"`). Evita saturar RAM y elimina lecturas repetitivas de disco.
  - **`fast_collate`:** apila tensores `float16` vía `np.stack` para esquivar el cuello de botella de `torch.stack(fp16)` en CPU.
  - **`run_ablation`:** ejecuta las 8 arquitecturas (3 semillas: `42, 1024, 2026`), AMP (`GradScaler` + `autocast("cuda")`), `batch_size=128`, `num_workers=0`, `pin_memory=False`, guardado atómico incremental en `results/metrics/ablation_full.json`, pesos `models/weights/*_best.pt` y limpieza explícita de memoria (`gc.collect()`, `torch.cuda.empty_cache()`).
- **[src/training/run_iterations.py](file:///home/miguelspc/Escritorio/hateful-memes-project/src/training/run_iterations.py)** — *Protocolo estricto sin fuga (`85/15`), ablaciones de regularización/calibración y regla de selección v2.*
  - **`fit_best_head`:** bucle de entrenamiento AMP reutilizable compartido con `train_synthetic_confounders.py`; selecciona la mejor época exclusivamente en `val_15` (`1 275` muestras) sin tocar `dev`.
  - **`predict` y `mc_logits`:** inferencia vectorizada normal, ciega ($\mathbf{v}=\mathbf{0}$) y con MC-Dropout ($K=5$ pasadas manteniendo solo `nn.Dropout` en modo `.train()`).
  - **`select_winner` (Regla v2):** filtra por `VAL_TOL = 0.002` alrededor del mejor `val_auroc` y desempata minimizando $\text{FPR}_{\text{conf}}|_{\text{TPR}=0.60} + \text{AURC}_{\text{conf}}^{\text{diag}}$ (invariante al umbral $\tau=0.5$).
  - Produce `results/metrics/iterations_clip_interaction.json`, `results/metrics/final_candidate_eval.json` y predicciones compactas en `results/predictions/*.npz`.
- **[src/training/train_synthetic_confounders.py](file:///home/miguelspc/Escritorio/hateful-memes-project/src/training/train_synthetic_confounders.py)** — *Reentrenamiento limpio sobre `train_85 + train_synth` (`800` pares).*
  - Reutiliza `fit_best_head`, `predict`, `mc_logits` y `eval_logits` de `run_iterations.py` ajustando dinámicamente `pos_weight` (`1.78 → 2.0949`).
  - Evalúa por separado en `dev_human_79` y `dev_synth_stress` (`N=500`), guardando `models/weights/*_synth_best.pt` y `results/metrics/synthetic_confounders_eval.json`.

### 3.4. Evaluación, Calibración y Estadística (`src/evaluation/`)

- **[src/evaluation/hitl_utils.py](file:///home/miguelspc/Escritorio/hateful-memes-project/src/evaluation/hitl_utils.py)** — *Núcleo matemático vectorizado (NumPy/SciPy, sin dependencia de PyTorch).*
  - Implementa `balance_weights` (equilibrado 50/50 de `val_15` para calibración), `fit_temperature` (*Temperature Scaling* por minimización escalar acotada de NLL), `ece_score` (15 bins), `best_f1_threshold`, `route_scores` (réplica exacta vectorizada de `SelectiveSafetyRouter`), `risk_coverage`, `aurc` (regla trapezoidal) y `core_metrics` (incluyendo `fpr_conf_at_tpr60`).
- **[src/evaluation/evaluate_selective.py](file:///home/miguelspc/Escritorio/hateful-memes-project/src/evaluation/evaluate_selective.py)** — *Evaluador Risk-Coverage sobre pesos entrenados (`*_best.pt`).*
  - Ejecuta `SelectiveSafetyRouter` muestra a muestra sobre `dev` y genera `results/metrics/selective_routing_eval.json`.
- **[src/evaluation/statistical_analysis.py](file:///home/miguelspc/Escritorio/hateful-memes-project/src/evaluation/statistical_analysis.py)** — *Motor de inferencia estadística rigurosa.*
  - Implementa Bootstrap estratificado por `(etiqueta × confounder)` ($B = 2000$), propagación conjunta de $S=3$ semillas (`joint_from_seed_matrix` con factor $\sqrt{S/(S-1)}$), test exacto de McNemar, corrección *step-down* de **Holm-Bonferroni** (`holm_adjust`), curvas de coste HITL para $\lambda \in \{10, 20, 50\}$ y cálculo de *queue lift*.
  - Modo base → `results/metrics/statistical_validation.json`; modo `--synthetic` → `results/metrics/statistical_validation_synthetic.json`.

### 3.5. Utilidades de Inferencia y Explicabilidad (`src/utils/`)

- **[src/utils/selective_router.py](file:///home/miguelspc/Escritorio/hateful-memes-project/src/utils/selective_router.py)** — *Enrutador Diagnóstico HITL de producción (`SelectiveSafetyRouter`).*
  - Ejecuta en inferencia (sin gradientes) la sonda contrafactual visual ($\mathbf{v} \leftarrow \mathbf{0}$) para medir $\Delta_{\text{vis}}$ y $K=5$ pasadas MC-Dropout para $\sigma^2_{\text{MC}}$, emitiendo `ALLOW`, `BLOCK` o `FLAG_FOR_HUMAN_REVIEW` con trazabilidad explícita del motivo (`HIGH_EPISTEMIC_UNCERTAINTY` o `UNIMODAL_TEXT_SHORTCUT_DETECTED`).
- **[src/utils/gradcam_engine.py](file:///home/miguelspc/Escritorio/hateful-memes-project/src/utils/gradcam_engine.py)** — *Motor Grad-CAM determinista (`DeterministicGradCAM`).*
  - Registra *hooks* *forward/backward* sobre el mapa espacial $7\times 7$ de ResNet-50 con limpieza garantizada en bloque `try/finally` para auditar qué regiones visuales sostienen la predicción.

---

## 4. Notebook, Resultados y Manuscritos (`notebooks/`, `results/`, `paper/`)

- **[notebooks/multimodal_safety_experiments.ipynb](file:///home/miguelspc/Escritorio/hateful-memes-project/notebooks/multimodal_safety_experiments.ipynb):** cuaderno reproducible de extremo a extremo (Fases 1–14) que lee los JSON en `results/metrics/`, genera dinámicamente todas las tablas y figuras en `results/figures/` y las exporta en formato vectorial hacia `paper/figures/`.
- **`results/metrics/*.json`:** registros JSON inmutables de cada etapa (`ablation_full.json`, `selective_routing_eval.json`, `iterations_clip_interaction.json`, `final_candidate_eval.json`, `statistical_validation.json`, `synthetic_confounders_eval.json`, `statistical_validation_synthetic.json`).
- **`paper/`:**
  - [paper/main.tex](file:///home/miguelspc/Escritorio/hateful-memes-project/paper/main.tex) + [paper/references.bib](file:///home/miguelspc/Escritorio/hateful-memes-project/paper/references.bib) → **[paper/main.pdf](file:///home/miguelspc/Escritorio/hateful-memes-project/paper/main.pdf)** (artículo IEEE de 9 páginas con 3 tablas y 9 figuras vectoriales).
  - [paper/presentation.tex](file:///home/miguelspc/Escritorio/hateful-memes-project/paper/presentation.tex) → **[paper/presentation.pdf](file:///home/miguelspc/Escritorio/hateful-memes-project/paper/presentation.pdf)** (presentación Beamer panorámica 16:9 de 19 diapositivas con estilo editorial limpio).
  - [paper/guion_presentacion.tex](file:///home/miguelspc/Escritorio/hateful-memes-project/paper/guion_presentacion.tex) → **[paper/guion_presentacion.pdf](file:///home/miguelspc/Escritorio/hateful-memes-project/paper/guion_presentacion.pdf)** (guion impreso en PDF).
  - `paper/figures/*.pdf`: las 9 figuras vectoriales del artículo + 4 figuras panorámicas de alta legibilidad diseñadas para la presentación (`pres_*.pdf`).

---

## 5. Comandos Exactos de Reproducción

### A. Verificación instantánea sin reentrenar (código + compilación de documentos)
```bash
# 1. Comprobar imports y forward pass de las 8 arquitecturas + SelectiveSafetyRouter
PYTHONPATH=. ./.venv/bin/python -c "import torch, src.models.fusion_zoo as fz, src.utils.selective_router as sr; print(fz.SUPPORTED_ARCHS)"

# 2. Compilar artículo IEEE y presentación Beamer
(cd paper && pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex)
(cd paper && pdflatex -interaction=nonstopmode presentation.tex && pdflatex -interaction=nonstopmode presentation.tex)
```

### B. Reproducción completa del pipeline experimental desde embeddings cacheados
```bash
PYTHONPATH=. ./.venv/bin/python src/training/run_iterations.py --variants text_only clip_concat clip_hadamard clip_interaction B1_ls0.05 B2_md0.20 B3_md0.35 C1_aux0.10 C2_aux0.40 C3_wd0.05
PYTHONPATH=. ./.venv/bin/python src/training/run_iterations.py --variants F_md0.35_ls0.05 --out results/metrics/final_candidate_eval.json
PYTHONPATH=. ./.venv/bin/python src/data/generate_synthetic_confounders.py
PYTHONPATH=. ./.venv/bin/python src/training/train_synthetic_confounders.py
PYTHONPATH=. ./.venv/bin/python src/evaluation/statistical_analysis.py
PYTHONPATH=. ./.venv/bin/python src/evaluation/statistical_analysis.py --synthetic
```
