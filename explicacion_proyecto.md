# Explicación del Proyecto y Bitácora Técnica: Moderación Multimodal Auditada

## 1. Visión General y Tesis de Ingeniería
Este proyecto aborda el problema del **aprendizaje de atajos unimodales (*Multimodal Shortcut Learning*)** en la detección de discurso de odio sobre memes (*Hateful Memes*). En lugar de depender de modelos fundacionales masivos de alta latencia, se diseña una **arquitectura ligera, explicable y estadísticamente auditada** capaz de:

1. **Diagnosticar cuándo la rama textual monopoliza la decisión** (*Modality Collapse*) ante pares mínimos contrafactuales (*benign confounders*).
2. **Mitigar la dominancia léxica** combinando representaciones multimodales alineadas (CLIP), interacciones multiplicativas y de discrepancia ($[\mathbf{v} \,\|\, \mathbf{t} \,\|\, \mathbf{v}\odot\mathbf{t} \,\|\, |\mathbf{v}-\mathbf{t}|]$), *Modality Dropout* y *Label Smoothing*.
3. **Abstenerse selectivamente (*Human-in-the-Loop*, HITL)** mediante un enrutador diagnóstico (`SelectiveSafetyRouter`) que combina incertidumbre epistémica (MC-Dropout) y sensibilidad visual contrafactual ($\Delta_{\text{vis}}$), reduciendo de forma estadísticamente significativa los falsos positivos autónomos en *confounders* ($p = 0.001$, $p_{\text{Holm}} = 0.008$).

---

## 2. Arquitectura del Pipeline (End-to-End)

### Fase A: Ingeniería de Datos y Validación Contrafactual (`src/data/`)
* **Dataset:** Facebook Hateful Memes (`8.500` muestras en `train`, `500` en `dev`, `1.000` en `test` sin etiquetas públicas).
* **Aislamiento de *Benign Confounders*:** Extracción en `dev` (`data/processed/dev_confounders.json`, `159` muestras totales, `79` benignas) de pares mínimos contrafactuales donde el texto o la imagen aislados inducen falsos positivos por atajo unimodal.
* **Extracción Offline (`fp16`) y Carga `LazyMultimodalDataset` (`memmap`):**
  * **Rama clásica:** `DistilBERT` (`768` dim) + mapas espaciales `layer4` de `ResNet-50` (`[2048, 7, 7]`, preservando topología espacial para atención cruzada y Grad-CAM).
  * **Rama alineada CLIP:** Embeddings visuales y textuales `fp16` (`512` dim cada uno).
  * **Eficiencia en memoria:** `LazyMultimodalDataset` compacta tensores en cachés `memmap` de solo lectura con `num_workers=0`, `pin_memory=False` y AMP (`autocast`), manteniendo el consumo de VRAM por debajo de `0.1–2.4 GB` en una RTX 5060 Ti (16 GB).

### Fase B: *Fusion Zoo* de 8 Arquitecturas (`src/models/fusion_zoo.py`)
Todas las arquitecturas proyectan a $d = 256$ y entrenan con pérdida multi-tarea ($\mathcal{L}_{\text{joint}} + \lambda_{\text{aux}}(\mathcal{L}_T + \mathcal{L}_V)$, `pos_weight=1.78`):

1. **`text_only`:** DistilBERT + MLP (techo unimodal léxico).
2. **`image_only`:** ResNet-50 + `CoordConv2d` + MLP (techo unimodal visual).
3. **`concat`:** Fusión tardía $[\mathbf{v} \,\|\, \mathbf{t}]$ sobre ResNet + DistilBERT.
4. **`hadamard`:** Interacción bilineal $[\mathbf{v} \,\|\, \mathbf{t} \,\|\, \mathbf{v} \odot \mathbf{t}]$ sobre ResNet + DistilBERT.
5. **`cross_attn`:** Atención cruzada espacial (`CoordConv2d` + MultiheadAttention 8 cabezas) donde el texto interroga los 49 tokens visuales ($7 \times 7$).
6. **`clip_concat`:** Concatenación $[\mathbf{v} \,\|\, \mathbf{t}]$ sobre embeddings CLIP.
7. **`clip_hadamard`:** Interacción $[\mathbf{v} \,\|\, \mathbf{t} \,\|\, \mathbf{v} \odot \mathbf{t}]$ sobre CLIP.
8. **`clip_interaction`:** Interacción completa $[\mathbf{v} \,\|\, \mathbf{t} \,\|\, \mathbf{v} \odot \mathbf{t} \,\|\, |\mathbf{v} - \mathbf{t}|]$ sobre CLIP para capturar simultáneamente alineamiento y discrepancia semántica inter-modal.

### Fase C: Auditoría Espacial y Router Selectivo HITL (`src/utils/`)
* **Grad-CAM Determinista (`gradcam_engine.py`):** *Hooks* nativos protegidos en bloques `try...finally` sin fugas de VRAM.
* **Enrutador Diagnóstico (`selective_router.py`):** Combina varianza epistémica $\sigma^2_{\text{MC}}$ ($K=5$ pasadas MC-Dropout) y caída de probabilidad contrafactual al anular la imagen ($\Delta_{\text{vis}} = |p(\mathbf{v}, \mathbf{t}) - p(\mathbf{0}, \mathbf{t})|$). Cuando una predicción positiva carece de respaldo visual (`UNIMODAL_TEXT_SHORTCUT_DETECTED`) o presenta alta incertidumbre, deriva a revisión humana (`FLAG_FOR_HUMAN_REVIEW`).

### Fase D: Despliegue Trazable y Validación Estadística (`src/api/`, `src/evaluation/`, `tests/`)
* **Microservicio FastAPI (`src/api/app.py`) y tests (`tests/test_safety_gate.py`):** Endpoint `POST /moderate` con trazabilidad `JSONL`.
* **Validación Estadística Sin Fuga (`src/training/run_iterations.py`, `src/evaluation/statistical_analysis.py`):** Partición interna 85/15 de `train`, Bootstrap jerárquico conjunto (datos + 3 semillas, $B=2000$), test exacto de McNemar y corrección *step-down* de Holm-Bonferroni ($\text{FWER} < 0.05$).

---

## 3. Resultados Consolidados y Auditoría Metodológica

### 3.1 Estudio Exploratorio del *Fusion Zoo* (8 arquitecturas, `results/metrics/ablation_full.json`)
> **Nota metodológica sobre selección en `dev`:** En esta primera barrida de 8 arquitecturas (3 semillas: `42, 1024, 2026`), el mejor checkpoint por semilla se eligió maximizando `AUROC` en `dev`. Como se demuestra en la Sección 3.2, reutilizar `dev` para seleccionar la época introduce un sesgo optimista de ~`+0.04` puntos de `AUROC` (`0.7241` vs. `0.6842` limpio). Se conserva intacto para trazabilidad comparativa entre familias de *backbones*.

| Arquitectura | AUROC (`dev`, selección en `dev`) | F1 ($\tau=0.5$) | FPR Benign Confounders ($\downarrow$) | Shortcut Gap ($\uparrow$) | Visual Delta ($\uparrow$) | AURC Conf. Clásico → Diagnóstico ($\downarrow$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `text_only` | `0.6373 ± 0.0015` | `0.4776 ± 0.0859` | `0.3249 ± 0.0879` | `0.0000` | `0.0000` | `0.0201 → 0.0082` |
| `image_only` | `0.5482 ± 0.0023` | `0.4734 ± 0.0220` | `0.2616 ± 0.0477` | `0.1104` | `0.1294` | `0.0129 → 0.0099` |
| `concat` | `0.6324 ± 0.0017` | `0.5818 ± 0.0512` | `0.3924 ± 0.1367` | `0.1019` | `0.1082` | `0.0183 → 0.0101` |
| `hadamard` | `0.6379 ± 0.0062` | `0.3892 ± 0.0955` | `0.1561 ± 0.0623`* | `0.1745` | `0.1714` | `0.0088 → 0.0028` |
| `cross_attn` | `0.6301 ± 0.0048` | `0.5508 ± 0.0343` | `0.2996 ± 0.0391` | `0.1091` | `0.1148` | `0.0189 → 0.0109` |
| `clip_concat` | `0.7108 ± 0.0061` | `0.5929 ± 0.0283` | `0.3333 ± 0.0569` | `0.2049` | `0.2361` | `0.0189 → 0.0162` |
| `clip_hadamard` | `0.7221 ± 0.0037` | `0.6006 ± 0.0199` | `0.2700 ± 0.0316` | `0.2662` | `0.2830` | `0.0190 → 0.0121` |
| **`clip_interaction`** | **`0.7241 ± 0.0018`** | `0.5579 ± 0.0327` | **`0.2321 ± 0.0260`** | `0.2587` | `0.2531` | **`0.0158 → 0.0109`** |

*\*Nota: el FPR bajo de `hadamard` (`0.1561`) se debe a un colapso conservador de recall (`F1 = 0.3892`), lo que motivó medir el FPR a recall igualado (`TPR = 0.60`) en la fase confirmatoria.*

### 3.2 Protocolo Estricto Sin *Leakage* y Veredicto Estadístico (`results/metrics/statistical_validation.json`)
Dividiendo `train.jsonl` en 85 % entrenamiento / 15 % validación interna (`random_state=0`) sin tocar `dev` durante el entrenamiento ni la calibración:

* **Salto multimodal real (`CLIP ≫ Texto`):** `clip_interaction` alcanza `AUROC = 0.6842` frente a `0.6249` en `text_only` ($\Delta = +0.0593$, $p = 0.009$) y reduce el `FPR Confounders @ TPR=0.60` de `0.5738` a `0.4093` (`−16.5 pp`).
* **Candidato confirmatorio (`F_md0.35_ls0.05`: `modality_dropout=0.35 + label_smoothing=0.05`):** Eleva las medias a `AUROC = 0.6918 ± 0.0047`, `F1 = 0.6339 ± 0.0164` (reduciendo 3.5× la varianza inter-semilla), `ECE = 0.0826` (`0.0634` con *Temperature Scaling*) y **`FPR Confounders @ TPR=0.60 = 0.3586`** (significativo frente a `text_only` tras Bootstrap conjunto + Holm-Bonferroni: **$p_{\text{Holm}} = 0.036 < 0.05$**; la mejora incremental de `−5.1 pp` sobre `clip_interaction` base queda como tendencia positiva no significativa, $p_{\text{Holm}} = 1.00$, al propagar la incertidumbre de 3 semillas).
* **Enrutamiento Diagnóstico HITL (8/8 tests significativos tras Holm-Bonferroni):** Reduce el `AURC Confounders` tanto en `clip_interaction` (`0.0283 → 0.0180`, $p_{\text{joint}} = 0.001$, **$p_{\text{Holm}} = 0.008$**) como en `F_md0.35_ls0.05` (`0.0319 → 0.0239`, $p_{\text{joint}} = 0.001$, **$p_{\text{Holm}} = 0.008$**), así como el `FPR Confounders` en coberturas del 90 %, 80 % y 70 % ($p_{\text{Holm}} \le 0.042$), recomendándose operar al **75 %–85 % de automatización** (15 %–25 % de revisión humana).
