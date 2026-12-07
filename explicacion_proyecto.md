# Explicación del Proyecto y Bitácora Técnica (Memoria 6 ECTS): Moderación Multimodal Auditada

## 1. Visión General y Justificación Académica (6 Créditos ECTS)
Este proyecto estudia de extremo a extremo el **aprendizaje de atajos unimodales (*Multimodal Shortcut Learning*)** en la detección de discurso de odio sobre memes (*Hateful Memes*). A diferencia de enfoques basados en grandes modelos fundacionales opacos y costosos de operar, diseñamos una **arquitectura ligera, explicable, estadísticamente auditada y apta para operación *Human-in-the-Loop* (HITL)** que responde a tres preguntas científicas:

1. **¿Por qué fallan las fusiones clásicas ante *benign confounders*?** Aislamos el efecto de la arquitectura de fusión (`concat`, `hadamard`, `cross_attn` con `CoordConv2d`) frente al alineamiento previo entre modalidades (`ResNet-50 + DistilBERT` desacoplados frente a `CLIP`), demostrando que sin alineamiento contrastivo la red colapsa hacia el texto (`AUROC ~0.63`), mientras que las interacciones en espacio CLIP ($[\mathbf{v} \,\|\, \mathbf{t} \,\|\, \mathbf{v}\odot\mathbf{t} \,\|\, |\mathbf{v}-\mathbf{t}|]$) capturan simultáneamente consonancia y contradicción irónica.
2. **¿Por qué no bastan `AUROC`, `F1@0.5` ni la selección en `dev`?** Cuantificamos un sesgo optimista de `+0.04` en `AUROC` al detener el entrenamiento usando `dev` (`0.7241` vs. `0.6842` limpio) y demostramos que `FPR Confounders` en umbral fijo $\tau=0.5$ premia modelos degenerados con bajo recall (`hadamard` `F1=0.389`, `text_only` `F1=0.453`). Por ello adoptamos un protocolo estricto sin fuga (`train_85`/`val_15`), la regla de selección **v2** invariante al umbral (`val_auroc` + `FPR Confounders @ TPR=0.60 + AURC Confounders`), calibración (`ECE` + *Temperature Scaling*) e inferencia mediante **Bootstrap jerárquico conjunto (datos + 3 semillas, $B=2000$) + Holm-Bonferroni ($\text{FWER} < 0.05$)**.
3. **¿Cómo mitigar y gobernar el riesgo residual en *confounders*?** Combinamos regularización anti-atajos (`modality_dropout=0.35`, `label_smoothing=0.05`), **enriquecimiento contrafactual sintético disjunto** (`train_synth=800`, `dev_synth_stress=500`) y un **Enrutador Selectivo Diagnóstico** (`SelectiveSafetyRouter`: $\sigma^2_{\text{MC}} + \Delta_{\text{vis}}$) calibrado con coste operativo HITL ($\lambda=20$).

---

## 2. Arquitectura del Pipeline (`src/`)

* **Fase A — Datos y Enriquecimiento Contrafactual (`src/data/`):**
  * Dataset *Hateful Memes* (`8.500` `train`, `500` `dev` con `79` *benign confounders* humanos en `dev_confounders.json`, `1.000` `test` sin etiquetas públicas).
  * Características `fp16` pre-extraídas (`DistilBERT` 768-d, `ResNet-50 layer4` `[2048,7,7]`, `CLIP ViT-B/32` 512-d) servidas vía `LazyMultimodalDataset` (`memmap`, `num_workers=0`, `pin_memory=False`, AMP, pico < 0.04 GB VRAM en CLIP).
  * `generate_synthetic_confounders.py`: construye `train_synth` (`800` pares `y=0`, 50 % ortogonales / 50 % superficie benigna, $\cos(\mathbf{v}_{\text{neg}}, \mathbf{v}_{\text{pos}}) < 0.45$) estrictamente dentro de `train_85` con cero solapamiento textual hacia `val_15` o `dev`, y el banco de estrés `dev_synth_stress` ($N=500$ pares sintéticos exclusivamente desde `dev` + $250$ positivos reales = $750$ muestras), preservando `dev_human_79` intacto.
* **Fase B — *Fusion Zoo* de 8 Arquitecturas (`src/models/fusion_zoo.py`):** Proyección latente $d=256$, pérdida multi-tarea ($\mathcal{L}_{\text{joint}} + \lambda_{\text{aux}}(\mathcal{L}_T + \mathcal{L}_V)$) y *Modality Dropout* textual.
* **Fase C — Auditoría Espacial y Router HITL (`src/utils/`):** `gradcam_engine.py` determinista sin fugas de VRAM y `selective_router.py` combinando varianza epistémica MC-Dropout ($K=5$) y caída contrafactual visual ($\Delta_{\text{vis}} = |p(\mathbf{v},\mathbf{t}) - p(\mathbf{0},\mathbf{t})|$).
* **Fase D — Validación Estadística Unificada (`src/evaluation/statistical_analysis.py`, `hitl_utils.py`):** Código refactorizado y compacto que ejecuta Bootstrap conjunto (datos + semillas), McNemar exacto y ajuste *step-down* de Holm-Bonferroni tanto en `dev_human_79` como en `dev_synth_stress` ($N=500$).

---

## 3. Resultados Consolidados

### 3.1 Estudio Exploratorio del *Fusion Zoo* (8 Arquitecturas, Selección en `dev`, `ablation_full.json`)
| Arquitectura | AUROC (`dev`, sel. en `dev`) | F1 ($\tau=0.5$) | FPR Benign Confounders ($\downarrow$) | Shortcut Gap | Visual Delta | AURC Conf. Clás. $\rightarrow$ Diag. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `text_only` | `0.6373 ± 0.0015` | `0.4776 ± 0.0859` | `0.3249 ± 0.0879` | `0.0000` | `0.0000` | `0.0201 → 0.0082` |
| `image_only` | `0.5482 ± 0.0023` | `0.4734 ± 0.0220` | `0.2616 ± 0.0477` | `0.1104` | `0.1294` | `0.0129 → 0.0099` |
| `concat` | `0.6324 ± 0.0017` | `0.5818 ± 0.0512` | `0.3924 ± 0.1367` | `0.1019` | `0.1082` | `0.0183 → 0.0101` |
| `hadamard` | `0.6379 ± 0.0062` | `0.3892 ± 0.0955` | `0.1561 ± 0.0623`* | `0.1745` | `0.1714` | `0.0088 → 0.0028` |
| `cross_attn` | `0.6301 ± 0.0048` | `0.5508 ± 0.0343` | `0.2996 ± 0.0391` | `0.1091` | `0.1148` | `0.0189 → 0.0109` |
| `clip_concat` | `0.7108 ± 0.0061` | `0.5929 ± 0.0283` | `0.3333 ± 0.0569` | `0.2049` | `0.2361` | `0.0189 → 0.0162` |
| `clip_hadamard` | `0.7221 ± 0.0037` | `0.6006 ± 0.0199` | `0.2700 ± 0.0316` | `0.2662` | `0.2830` | `0.0190 → 0.0121` |
| **`clip_interaction`** | **`0.7241 ± 0.0018`** | `0.5579 ± 0.0327` | **`0.2321 ± 0.0260`** | `0.2587` | `0.2531` | **`0.0158 → 0.0109`** |

*\*FPR engañosamente bajo por colapso de sensibilidad (`F1 = 0.3892`).*

### 3.2 Protocolo Estricto Sin Fuga y Validación Ampliada (`dev_human_79` vs. `dev_synth_stress` $N=500$)
* **Sin aumentación sintética (`statistical_validation.json`):** `clip_interaction` obtiene `AUROC = 0.6842` (`FPR@TPR60 = 0.4093`) y `F_md0.35_ls0.05` eleva `AUROC = 0.6918`, `F1 = 0.6339` (3.5× menor varianza entre semillas), `ECE = 0.0826` (`0.0634` TS) y `FPR@TPR60 = 0.3586` ($p_{\text{Holm}} = 0.0360$ vs. `text_only`). El Enrutamiento Diagnóstico HITL supera al clásico en **`8/8` contrastes** ($p_{\text{Holm}} \in [0.0080, 0.0420]$).
* **Con enriquecimiento contrafactual sintético (`synthetic_confounders_eval.json`, `statistical_validation_synthetic.json`):**
  * **Benchmark humano oficial (`dev_human_79`):** Cero degradación de `AUROC` (`clip_interaction`: `0.6842 → 0.6924`; `F_md0.35_ls0.05`: `0.6909`) y reducción de `FPR@TPR60` hasta **`0.3333`** (`−7.60 pp`) y **`0.3291`** (`−2.95 pp`), con $p_{\text{Holm}} = 0.0120$ frente a `text_only_synth`.
  * **Banco sintético ampliado (`dev_synth_stress`, $N=500$):** Estrechamiento del IC 95 % entre **`1.46×` y `1.97×`**; `text_only` permanece en `AUROC=0.5000` / `FPR@60=0.6000`, mientras `F_md0.35_ls0.05_synth` (`0.4113`) y `clip_interaction_synth` (`0.4133`) lo superan con $p_{\text{Holm}} = 0.0060$ ($0.0140$ en familia ómnibus $m=14$). Además, **`F_md0.35_ls0.05_synth` logra `4/4` contrastes HITL significativos tras Holm-Bonferroni** (`AURC Conf.`: `0.1641 → 0.1460`, $p_{\text{Holm}} = 0.0080$; coberturas 90 %–70 %: $p_{\text{Holm}} \le 0.0420$).
