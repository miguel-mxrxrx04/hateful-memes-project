# Guion de Defensa Completo (15 Minutos), Teoría Clave y Banco de Preguntas

**Proyecto:** *Mitigación de Atajos Unimodales en Moderación Multimodal Auditada* (`hateful-memes-project`)  
**Autor:** Miguel Morera — ETSISI, Universidad Politécnica de Madrid (UPM)  
**Material sincronizado:** [paper/presentation.pdf](file:///home/miguelspc/Escritorio/hateful-memes-project/paper/presentation.pdf) (19 diapositivas) y [paper/main.pdf](file:///home/miguelspc/Escritorio/hateful-memes-project/paper/main.pdf) (9 páginas, formato IEEE).

---

## Parte 1 — Mapa de Tiempos (15:00 Minutos Exactos)

| Bloque narrativo (estructura clásica CVPR/NeurIPS) | Diapositivas | Tramo | Duración |
| :--- | :---: | :---: | :---: |
| **1. Problemática, Estado del Arte y Motivación** | Diap. 1 – 4 | `00:00 – 03:15` | 3 min 15 s |
| **2. Métricas Justas, Trampas Metodológicas e Ingeniería Local** | Diap. 5 – 8 | `03:15 – 06:45` | 3 min 30 s |
| **3. Auditoría *Leak-Free*, Calibración, Contrafactuales y Estadística** | Diap. 9 – 13 | `06:45 – 10:45` | 4 min 00 s |
| **4. Enrutamiento Diagnóstico HITL, Coste, Trazas y Cierre** | Diap. 14 – 19 | `10:45 – 15:00` | 4 min 15 s |

> **Regla de oro para el directo:** no leas fórmulas en voz alta ni recites tablas celda a celda. Señala el elemento visual clave de cada diapositiva, respeta las marcas **`[PAUSA]`** (1–2 segundos de silencio para que el tribunal asimile la cifra o gráfica) y enlaza cada bloque con una frase de transición.

---

## Parte 2 — Guion Cronometrado Diapositiva por Diapositiva (15 Minutos)

### Bloque 1 — Problemática, Estado del Arte y Motivación (`00:00 – 03:15`)

#### Diap. 1 — Portada (`00:00 – 00:35` · 35 s)
> Buenos días. Hoy presento nuestro trabajo sobre **mitigación de atajos unimodales en moderación multimodal de memes**. A lo largo de la exposición veremos por qué un clasificador que parece rendir bien sobre el papel puede censurar contenido inocente con total confianza, cómo resolvimos el cuello de botella de cómputo en una sola GPU local con menos de `0.04 GB` de VRAM y cómo validamos —con Bootstrap conjunto y Holm-Bonferroni— un enrutador *Human-in-the-Loop* capaz de automatizar el **85 % del tráfico** reduciendo el coste operativo un **25.8 %**. `[PAUSA]` Para entender el problema en diez segundos, vamos a un caso real.

#### Diap. 2 — El Problema Real: *Benign Confounders* y Atajos Unimodales (`00:35 – 01:30` · 55 s)
> *(Señalar las dos imágenes de los tractores.)* Estas dos imágenes reales pertenecen al conjunto `dev` de *Hateful Memes* y llevan **exactamente la misma frase**. A la izquierda vemos un tractor antiguo: es un meme totalmente inocente (`y = 0`). A la derecha, la misma frase sobre una ilustración de esclavitud se convierte en discurso de odio (`y = 1`).
>
> El problema de las redes estándar es el **aprendizaje de atajos unimodales**: como el texto tiene palabras gatillo fáciles de memorizar, el clasificador ignora la imagen y bloquea el meme inocente —lo que llamamos un ***benign confounder***— con falsa seguridad. `[PAUSA]`

#### Diap. 3 — Más Ejemplos Reales: Cambiar Solo la Foto Invierte la Etiqueta (`01:30 – 02:20` · 50 s)
> *(Señalar Par 1 a la izquierda y Par 2 a la derecha.)* Aquí vemos dos pares reales más evaluados con nuestro modelo final. En el Par 1, leer solo el texto *"toda cocina necesita una sandwichera"* dispara una alarma de `0.62`, pero ver la sandwichera real reduce el riesgo a **`0.46`** (`ALLOW`), mientras que la foto de la mujer lo sube a `0.67`. En el Par 2, con *"me encanta mi olla de cocción lenta"*, ver la olla real baja el riesgo a **`0.34`**, y cambiar solo la foto por una persona dispara la alerta a **`0.84`** (`BLOCK`). El significado es estrictamente composicional. `[PAUSA]`

#### Diap. 4 — Trabajos Previos y Motivación: De *Hateful Memes* a *Hate-CLIPper* (`02:20 – 03:15` · 55 s)
> *(Recorrer columna izquierda y luego la tarjeta derecha.)* En la literatura hay dos hitos que guían nuestro diseño. Primero, **Kiela et al. (NeurIPS 2020)** crearon *Hateful Memes* y mostraron que fusionar extractores independientes (CNN + BERT) queda muy lejos del criterio humano. Segundo, **Hate-CLIPper (Kumar y Nandakumar, ACL 2022)** dio un salto usando el espacio contrastivo ya alineado de **CLIP** más el producto de Hadamard ($\mathbf{v}\odot\mathbf{t}$).
>
> Sin embargo, detectamos **tres vacíos claros**: primero, $\mathbf{v}\odot\mathbf{t}$ mide *consonancia*, pero no explicita la **contradicción** ($|\mathbf{v}-\mathbf{t}|$); segundo, la evaluación habitual sufre fuga en `dev` y el sesgo del umbral fijo `0.5`; y tercero, falta una red de seguridad **HITL** que detecte atajos sobreconfiados en inferencia. `[PAUSA]`

---

### Bloque 2 — Métricas, Trampas Metodológicas e Ingeniería Local (`03:15 – 06:45`)

#### Diap. 5 — Cómo Medimos el Éxito (y por qué falla $\tau = 0.5$) (`03:15 – 04:15` · 60 s)
> *(Señalar las 4 métricas y después el bloque inferior.)* Evaluamos con cuatro métricas complementarias: **AUROC** para ordenación global, **ECE** para honestidad probabilística, **AURC** para medir cuánto baja el error al derivar casos dudosos a un humano, y **$\text{FPR}_{\text{conf}}$ a sensibilidad igualada (`TPR = 0.60`)**.
>
> ¿Por qué abandonamos el umbral fijo `0.5`? Mirad el caso del bloque inferior: en `0.5`, `concat` marcaba `39.2 %` de falsos positivos y parecía peor que `text_only` (`31–32 %`). Era un espejismo: `text_only` apenas detectaba odio (`F1 = 0.45`). En cuanto igualamos el *recall* al `60 %`, **`text_only` se dispara al `57.4 %`** de falsos positivos en *confounders*, dejando al descubierto su ceguera visual. `[PAUSA]`

#### Diap. 6 — Tres Trampas Metodológicas que Desmontamos (`04:15 – 05:00` · 45 s)
> *(Barrer las 3 columnas.)* A lo largo del proyecto desmontamos tres vicios frecuentes: uno, sustituir $\tau=0.5$ por sensibilidad igualada; dos, eliminar el ***data leakage* en `dev`** —como `test` no tiene etiquetas públicas, elegir época mirando `dev` inflaba el AUROC en 4 puntos (`0.724` frente a `0.684`), así que separamos un `85/15` interno en `train`—; y tres, propagar siempre las 3 semillas con corrección de Holm-Bonferroni para no vender ruido como mejora. `[PAUSA]`

#### Diap. 7 — Ingeniería Local: Congelación, `fp16` y `np.memmap` (`05:00 – 05:55` · 55 s)
> *(Señalar el diagrama superior y el código real de la derecha.)* A nivel de ingeniería, el reto era iterar con rigor en una sola GPU RTX 5060 Ti sin colapsar RAM ni VRAM. En lugar de reentrenar *backbones* gigantes, congelamos explícitamente ResNet-50, DistilBERT y CLIP (`requires_grad_(False)` y `torch.no_grad()`), guardamos las características en `fp16` y las leemos bajo demanda desde disco con `np.memmap` en `LazyMultimodalDataset`.
>
> Gracias a esto entrenamos 3 semillas de CLIP con un pico inferior a **`0.04 GB` de VRAM**. Además, en ResNet preservamos la rejilla espacial $7\times 7$ con `CoordConv2d` para habilitar atención cruzada espacial y mapas Grad-CAM. `[PAUSA]`

#### Diap. 8 — El *Fusion Zoo* (8 Arquitecturas) y Vector de Interacción (`05:55 – 06:45` · 50 s)
> *(Señalar las 2 familias a la izquierda y el bloque `elif` a la derecha.)* Sobre esa infraestructura construimos una escalera controlada de **8 arquitecturas**: 5 sobre *backbones* desacoplados (ResNet + DistilBERT) y 3 sobre el espacio alineado de **CLIP**, proyectados todos simétricamente a $d=256$ con `LayerNorm + GELU`.
>
> En el código real de `fusion_zoo.py` veis nuestra extensión de *Hate-CLIPper*, `clip_interaction`: concatenamos $\mathbf{v}$, $\mathbf{t}$, el producto de Hadamard ($\mathbf{v}\odot\mathbf{t}$, **consonancia**) y la discrepancia absoluta ($|\mathbf{v}-\mathbf{t}|$, **contradicción e ironía**), entrenados con cabezas auxiliares unimodales y *Modality Dropout* textual. `[PAUSA]`

---

### Bloque 3 — Auditoría *Leak-Free*, Calibración, Contrafactuales y Estadística (`06:45 – 10:45`)

#### Diap. 9 — Primer Hallazgo y Auditoría Honesta (`dev` vs. *Leak-Free*) (`06:45 – 07:35` · 50 s)
> *(Señalar barras azules izquierda y tabla derecha.)* En la gráfica izquierda el veredicto es nítido: las 5 fusiones sin CLIP se estancan en el techo del texto ($\approx 0.63$), y el FPR bajo de `hadamard` es un artefacto de su F1 hundido (`0.389`). Solo CLIP rompe ese techo.
>
> Y aquí nuestra auditoría honesta: al quitar la selección en `dev` usando `val_15`, el AUROC baja de `0.7241` a **`0.6842`** y empata con `clip_concat`. Aun así, la superioridad de CLIP frente a `text_only` sigue siendo sólida y significativa (`+0.059`, `p_joint = 0.015`). `[PAUSA]`

#### Diap. 10 — Regularización Anti-Atajos y Calibración (`ECE` y `FPR@60`) (`07:35 – 08:25` · 50 s)
> *(Señalar la franja superior y ambas gráficas.)* Para estabilizar el modelo y calibrar sus probabilidades combinamos **Modality Dropout al `35 %`** —tapamos el texto un tercio de las veces en entrenamiento para forzar a mirar la foto— con **Label Smoothing (`0.05`)** y *Temperature Scaling* ajustado solo en `val_15`.
>
> El candidato confirmatorio `F_md0.35_ls0.05` reduce **`3.5×` la varianza de F1 entre semillas**, acerca la curva de calibración verde a la diagonal (`ECE` baja de `0.1072` a **`0.0634`**) y logra el menor `FPR@60` en humanos (`0.3586`, significativo tras Holm-Bonferroni frente al texto, `p_Holm = 0.036`). `[PAUSA]`

#### Diap. 11 — Cuello de Botella ($n=79$) y Contrafactuales Sintéticos Disjuntos (`08:25 – 09:15` · 50 s)
> *(Señalar los 3 bloques izquierdos y las 3 aserciones del código.)* Pero había un cuello de botella estructural: `dev` solo tiene **79 *benign confounders* humanos**, así que cada ejemplo pesa `1.26 %` y los IC 95 % superan $\pm 11$ puntos porcentuales.
>
> Diseñamos un enriquecimiento contrafactual **estrictamente disjunto**: `800` pares sintéticos `y = 0` generados *solo* con `train_85` —excluyendo `val_15` y los **103 textos compartidos** con `dev`—, y un banco de estrés aparte de **`N = 500` *confounders*** sacados exclusivamente de `dev`, manteniendo los 79 humanos intactos y verificados con aserciones formales anti-fuga. `[PAUSA]`

#### Diap. 12 — Rigor Estadístico: Bootstrap Conjunto y Holm-Bonferroni (`09:15 – 09:55` · 40 s)
> *(Señalar izquierda y luego derecha.)* Para blindar las conclusiones usamos **Bootstrap jerárquico conjunto** ($B=2000$), remuestreando a la vez memes y las 3 semillas. Ved su utilidad: en F1, variar solo memes daba `p = 0.001`, pero al propagar las semillas sube a `0.244` y evitamos un falso titular. Y con **Holm-Bonferroni** controlamos que al hacer 14 tests en paralelo el error familiar siga por debajo del `5 %`, en vez del `51 %` de falsos positivos que daría no corregir. `[PAUSA]`

#### Diap. 13 — Resultados tras Enriquecimiento Sintético ($n=79$ vs. $N=500$) (`09:55 – 10:45` · 50 s)
> *(Señalar tabla superior y el panel derecho de anchura de IC.)* Siempre reportamos ambos bancos por separado. En los **79 humanos oficiales** no hay degradación: `clip_interaction` sube a `0.6924` de AUROC y ambos CLIP bajan su `FPR@60` hasta **`0.3291`** (`p_Holm = 0.012` vs. texto). En el banco de estrés **$N=500$**, las barras derechas muestran que el ancho del IC 95 % se encoge hasta **`1.97×`**; `text_only` queda clavado en el azar (`0.60`) mientras CLIP baja a **`0.4113`** (`p_Holm = 0.006`). Y con total honestidad: entre variantes CLIP hay empate puntual en clasificación directa; la verdadera diferencia aparece en HITL. `[PAUSA]`

---

### Bloque 4 — Enrutamiento HITL, Coste Operativo, Trazas y Cierre (`10:45 – 15:00`)

#### Diap. 14 — Enrutamiento Selectivo Diagnóstico (`SelectiveSafetyRouter`) (`10:45 – 11:40` · 55 s)
> *(Señalar fórmula izquierda y bloque `elif` a la derecha.)* Un enrutador clásico solo pide ayuda cuando $p \approx 0.5$, así que si un atajo textual dispara $p = 0.95$ ignorando la foto, bloquea sin dudar.
>
> Nuestro **`SelectiveSafetyRouter`** ejecuta en inferencia, sin gradientes, una **sonda contrafactual visual**: vuelve a pasar el meme poniendo la imagen a cero y mide $\Delta_{\text{vis}} = |p(\mathbf{v},\mathbf{t}) - p(\mathbf{0},\mathbf{t})|$. Si el modelo quiere bloquear pero tapar la foto apenas cambia la salida ($\Delta_{\text{vis}} < 0.12$), o si la varianza por MC-Dropout es alta, lo deriva automáticamente a revisión humana. `[PAUSA]`

#### Diap. 15 — Evidencia HITL en Benchmark Humano ($n=79$) (`11:40 – 12:25` · 45 s)
> *(Recorrer de izquierda a derecha las curvas azul y roja.)* Aquí se ve el impacto más contundente del trabajo. De izquierda a derecha pasamos del `100 %` al `50 %` de automatización derivando los casos más sospechosos a humanos. La línea azul (enrutador clásico) es prácticamente plana; en cambio, **la curva roja (Enrutador Diagnóstico) cae de inmediato**, ahorrando entre `10` y `14.4` puntos porcentuales al `70 %` de cobertura y ganando **8 de 8 contrastes tras Holm-Bonferroni** (`p_Holm = 0.008`). Además, en *red teaming* tapando la foto a 50 memes de odio, permitió **`0/50` bloqueos autónomos**. `[PAUSA]`

#### Diap. 16 — Evidencia HITL en Estrés Ampliado ($N=500$) (`12:25 – 13:00` · 35 s)
> *(Señalar ambos paneles y el resumen inferior derecho.)* Al llevar el sistema al banco de estrés de 500 *confounders*, aparece la ventaja decisiva de nuestra regularización: **`F_md0.35_ls0.05_synth` es el único modelo que supera los 4 de 4 contrastes HITL tras Holm-Bonferroni** (`p_Holm = 0.008` en `AURC_conf`), reduciendo simultáneamente el error global y los falsos positivos en *confounders* gracias a su baja varianza inter-semilla. `[PAUSA]`

#### Diap. 17 — Punto Operativo de Negocio HITL ($\lambda = 20$) (`13:00 – 13:40` · 40 s)
> *(Señalar el mínimo en `85 %` del panel izquierdo y el `lift` derecho.)* Traducido a coste operativo —cuando un bloqueo injusto cuesta $\lambda = 20$ veces una revisión manual, con un tope del `30 %` de carga humana—, el mínimo de la curva roja cae justo en **85 % automatizado y solo 15 % de revisión manual**. Eso logra un ahorro neto significativo del **`25.8 %`** y una cola humana con un ***lift* de `2.50×`** frente a revisar al azar. `[PAUSA]`

#### Diap. 18 — Trazas Cualitativas Reales en `dev` (`13:40 – 14:20` · 40 s)
> *(Señalar Caso A izquierda y Caso B derecha.)* Cerramos el ciclo con dos trazas reales en `dev` que ilustran nuestra **defensa en profundidad**. En el Caso A (los tractores del inicio), el entrenamiento contrafactual ya absuelve el tractor (`p = 0.44`, `ALLOW`) y bloquea la esclavitud (`Δ_vis = 0.24`). Y en el Caso B, cuando el texto todavía engaña al modelo en el meme inocente de cocina (`ID: 56124`, `p = 0.62`), el router detecta `Δ_vis = 0.019 < 0.12`, dispara `UNIMODAL_TEXT_SHORTCUT` y **salva el contenido inocente** mientras bloquea el meme de odio real (`Δ_vis = 0.202`). `[PAUSA]`

#### Diap. 19 — Conclusiones y Limitaciones (`14:20 – 15:00` · 40 s)
> *(Resumir los 3 ejes a la izquierda y mencionar brevemente las limitaciones.)* En resumen: primero, el rigor metodológico —protocolo sin fuga `85/15`, sensibilidad igualada y Holm-Bonferroni— cambia radicalmente las conclusiones frente a métricas infladas; segundo, el enriquecimiento contrafactual disjunto baja los falsos positivos humanos a `32.9 %` sin degradar AUROC y estrecha los IC casi a la mitad; y tercero, la combinación de regularización anti-atajos y Enrutamiento Diagnóstico permite operar con seguridad al `85 %` de automatización. Dejamos documentadas nuestras limitaciones —recombinación en embeddings, *shift* `val_15`→`dev` y dependencia de $\lambda$— como hoja de ruta futura. Muchas gracias; quedo a vuestra disposición para las preguntas.

---

## Parte 3 — Teoría Clave Explicada (Intuición + Fórmula)

### 1. Aprendizaje Contrastivo en CLIP (Radford et al., ICML 2021)
- **Intuición:** En lugar de entrenar una CNN para clasificar gatos/perros (ImageNet) y un BERT solo con texto por separado, CLIP entrena un codificador visual $E_V$ y otro textual $E_T$ a la vez sobre 400M de pares imagen-pie de foto para que las parejas reales tengan similitud coseno alta y las no emparejadas baja. Por eso imagen y texto ya "hablan el mismo idioma" antes de entrenar nuestra cabeza de fusión.
- **Fórmula (pérdida contrastiva simétrica InfoNCE):**
  $$\mathcal{L}_{\text{CLIP}} = -\frac{1}{2B}\sum_{i=1}^{B}\left[\log\frac{\exp(\cos(\mathbf{e}_{V,i},\mathbf{e}_{T,i})/\tau_c)}{\sum_{j=1}^B \exp(\cos(\mathbf{e}_{V,i},\mathbf{e}_{T,j})/\tau_c)} + \log\frac{\exp(\cos(\mathbf{e}_{T,i},\mathbf{e}_{V,i})/\tau_c)}{\sum_{j=1}^B \exp(\cos(\mathbf{e}_{T,i},\mathbf{e}_{V,j})/\tau_c)}\right]$$

### 2. Proyección Simétrica al Espacio Común $d=256$ (`Linear + LayerNorm + GELU`)
- **Intuición:** Las características crudas de distintas modalidades tienen dimensiones y normas estadísticas diferentes (ResNet $2048$, DistilBERT $768$, CLIP $512$). Si las multiplicamos o restamos directamente, la modalidad con mayor varianza domina el gradiente. Proyectar ambas a $d=256$ y normalizarlas con `LayerNorm` asegura igual escala numérica antes de operar.
- **Fórmula:**
  $$\mathbf{v} = \text{GELU}\!\left(\text{LayerNorm}(\mathbf{W}_V \mathbf{e}_V + \mathbf{b}_V)\right) \in \mathbb{R}^{256}, \qquad \mathbf{t} = \text{GELU}\!\left(\text{LayerNorm}(\mathbf{W}_T \mathbf{e}_T + \mathbf{b}_T)\right) \in \mathbb{R}^{256}$$

### 3. Rejilla Espacial $7\times 7$ y `CoordConv2d` (Liu et al., NeurIPS 2018)
- **Intuición:** Las convoluciones estándar son invariantes a la traslación, pero en un meme *dónde* está cada objeto importa (texto arriba/abajo, sujeto central). Al conservar el mapa `layer4` de ResNet-50 ($2048\times 7\times 7$) y concatenarle dos canales fijos de coordenadas $(x, y) \in [-1,1]^2$ antes de la convolución $1\times 1$, preservamos la geometría de los 49 bloques espaciales para que `cross_attn` atienda a regiones concretas y podamos generar mapas de calor **Grad-CAM**.
- **Fórmula:**
  $$\mathbf{V}_s = \text{GELU}\!\left(\text{BatchNorm}\!\left(\text{Conv}_{1\times 1}\big([\mathbf{V}_{\text{res}} \,\|\, \mathbf{X}_{\text{grid}} \,\|\, \mathbf{Y}_{\text{grid}}]\big)\right)\right) \in \mathbb{R}^{256 \times 7 \times 7}$$

### 4. Producto de Hadamard ($\mathbf{v}\odot\mathbf{t}$) vs. Discrepancia ($|\mathbf{v}-\mathbf{t}|$)
- **Intuición:** La concatenación $[\mathbf{v}\,\|\,\mathbf{t}]$ obliga a la MLP a aprender interacciones bilineales desde cero con pocos datos ($7\,225$ muestras). El producto elemento a elemento $\mathbf{v}\odot\mathbf{t}$ (inspirado en *Hate-CLIPper*) activa las coordenadas donde imagen y texto **coinciden** (consonancia semántica); añadir $|\mathbf{v}-\mathbf{t}|$ expone explícitamente las dimensiones donde **se contradicen** (ironía, sarcasmo o *benign confounders*).
- **Fórmula (`clip_interaction`):**
  $$\mathbf{h} = \big[\mathbf{v} \,\|\, \mathbf{t} \,\|\, (\mathbf{v} \odot \mathbf{t}) \,\|\, |\mathbf{v} - \mathbf{t}|\big] \in \mathbb{R}^{1024}$$

### 5. `Modality Dropout` vs. `MC-Dropout` (¡Diferencia clave!)
- **`Modality Dropout` (solo entrenamiento, regularización anti-atajo):** En cada lote de entrenamiento, con probabilidad $p_{\text{md}} = 0.35$, multiplicamos el embedding textual completo por cero ($\mathbf{m} \sim \text{Bernoulli}(1 - p_{\text{md}})$). Obliga a la red a extraer señal de la imagen en lugar de vivir del texto.
- **`MC-Dropout` (solo inferencia, incertidumbre epistémica, Gal & Ghahramani 2016):** Mantenemos activas las capas `nn.Dropout(0.3)` del clasificador MLP durante $K = 5$ pasadas *forward* sobre el mismo meme y medimos la dispersión de sus probabilidades:
  $$\sigma^2_{\text{MC}}(x) = \frac{1}{K}\sum_{k=1}^{K}\big(p^{(k)}(x) - \bar{p}(x)\big)^2$$
  Si las 5 pasadas discrepan mucho, el meme cae en una zona mal cubierta por el entrenamiento (alta incertidumbre epistémica).

### 6. `Label Smoothing` ($\epsilon = 0.05$) y `Temperature Scaling` (Guo et al., ICML 2017)
- **Intuición:** La entropía cruzada con objetivos duros $\{0, 1\}$ empuja los logits hacia $\pm\infty$ y genera redes sobreconfiadas. *Label Smoothing* suaviza los objetivos durante el entrenamiento ($y_\epsilon = (1-\epsilon)y + 0.5\epsilon$, llevando `0 → 0.025` y `1 → 0.975`). Luego, tras entrenar, *Temperature Scaling* ajusta un único escalar $T > 0$ en `val_15` (sin tocar `dev` ni alterar el orden/AUROC) minimizando la NLL ponderada al 50/50:
  $$p_T(x) = \sigma\!\left(\frac{z(x)}{T}\right)$$

### 7. Métricas Clave: `ECE`, `FPR@TPR=0.60`, `AURC`, Coste HITL y *Lift*
- **ECE (*Expected Calibration Error*):** Divide $[0, 1]$ en $M=15$ intervalos $B_m$ y mide la desviación media ponderada entre confianza media y frecuencia real de aciertos:
  $$\text{ECE} = \sum_{m=1}^{M}\frac{|B_m|}{N}\,\big|\text{acc}(B_m) - \text{conf}(B_m)\big|$$
- **$\text{FPR}_{\text{conf}}|_{\text{TPR}=0.60}$:** Fija el umbral $\tau_{0.60}$ en el cuantil $q_{0.40}$ de los logits de memes de odio reales (forzando exactamente un `60 %` de detección de odio en todos los modelos) y mide qué fracción de los *benign confounders* ($i \in \mathcal{C}_0$) supera ese umbral. Elimina el engaño de modelos pasivos en $\tau = 0.5$.
- **AURC (*Area Under Risk-Coverage Curve*):** Ordena los memes del más seguro al más incierto según el score $u(x)$, calcula el riesgo $R(c)$ sobre la fracción automatizada $c \in [0.50, 1.00]$ e integra $\text{AURC} = \int_{0.50}^{1.00} R(c)\,dc$ (menor es mejor).
- **Coste operativo HITL ($\lambda$) y *Queue Lift*:**
  $$\text{Coste}_\lambda(c) = \frac{\lambda}{N}\sum_{i \in \mathcal{A}(c)} \mathbb{I}[i \in \mathcal{C}_0 \wedge \hat{y}_i = 1] + (1 - c), \qquad \text{Lift}(c) = \frac{\text{Precisión}_{\text{FP-conf}}(\text{cola } 1-c)}{\text{Prevalencia}_{\text{FP-conf}}(c=1)}$$

### 8. Enrutamiento Selectivo Diagnóstico ($\Delta_{\text{vis}}$ y $u_{\text{diag}}$)
- **Intuición:** Un atajo léxico bloquea con $p \approx 0.95$ sin mirar la foto. Al ejecutar una segunda pasada anulando el tensor visual ($\mathbf{v} \leftarrow \mathbf{0}$), medimos $\Delta_{\text{vis}}(x) = |p(\mathbf{v},\mathbf{t}) - p(\mathbf{0},\mathbf{t})|$. Si el modelo quiere bloquear ($\hat{y}=1$) pero $\Delta_{\text{vis}}$ es diminuto, la decisión carece de respaldo visual y se penaliza en el ranking de riesgo:
  $$u_{\text{diag}}(x) = 10\,\sigma^2_{\text{MC}}(x) + 0.3\,u_{\text{clás}}(x) + \mathbb{I}[\hat{y}=1]\max(0,\, 0.25 - \Delta_{\text{vis}}(x))$$

### 9. Bootstrap Jerárquico Conjunto ($B=2000$) y Holm-Bonferroni
- **Intuición:** Un bootstrap estándar solo varía los datos evaluados y finge que el entrenamiento neuronal es determinista. Nosotros combinamos remuestreo estratificado de memes $I_b$ con remuestreo multinomial sobre las $S=3$ semillas reescaladas de forma insesgada:
  $$\tilde{R}^{(m)}_{s,b} = \bar{R}^{(m)}_{\cdot,b} + \sqrt{\frac{S}{S-1}}\big(R^{(m)}_{s,b} - \bar{R}^{(m)}_{\cdot,b}\big)$$
- **Holm-Bonferroni (*step-down*):** Al evaluar $M$ hipótesis a la vez, ordenamos sus $p$-valores de menor a mayor $p_{(1)} \le \dots \le p_{(M)}$ y calculamos el $p$-valor ajustado secuencialmente:
  $$p^{\text{Holm}}_{(k)} = \min\!\Big(1,\, \max_{j \le k} (M - j + 1)\,p_{(j)}\Big)$$
  Garantiza que la probabilidad de cometer **aunque sea un solo falso positivo** en toda la familia de pruebas sea $< 0.05$ ($\text{FWER} < 0.05$).

---

## Parte 4 — Banco de 12 Preguntas Difíciles de Tribunal (Respuestas de 3–4 Frases)

### 1. ¿Cuál es realmente vuestra aportación original frente a *Hateful Memes* (2020) y *Hate-CLIPper* (2022)?
> *Hate-CLIPper* propuso CLIP + producto de Hadamard ($\mathbf{v}\odot\mathbf{t}$) para maximizar AUROC en clasificación cerrada, sin estudiar *benign confounders*, calibración ni abstención. Nosotros ampliamos ese vector con la discrepancia explícita $|\mathbf{v}-\mathbf{t}|$, auditamos y corregimos dos sesgos graves de evaluación (fuga en `dev` y umbral fijo `0.5`), introducimos un enriquecimiento contrafactual sintético estrictamente disjunto (`train_synth=800` / `dev_synth_stress=500`) y proponemos el **`SelectiveSafetyRouter`** basado en ablación visual contrafactual ($\Delta_{\text{vis}}$) + MC-Dropout con validación estadística conjunta y modelo de coste HITL.

### 2. ¿Por qué congelasteis ResNet, DistilBERT y CLIP en lugar de hacer *fine-tuning* completo o usar un VLM grande (LLaVA, Qwen-VL)?
> En primer lugar, por restricción realista de hardware y rigor experimental: congelar los extractores (`requires_grad_(False)`) y cachear tensores `fp16` con `np.memmap` nos permitió entrenar 8 arquitecturas × 3 semillas + ablaciones + contrafactuales con picos inferiores a `0.04 GB` de VRAM y tiempos de segundos por semilla, haciendo posible un análisis estadístico riguroso con 3 semillas y $B=2000$ réplicas. En segundo lugar, hacer *fine-tuning* completo de CLIP sobre solo $7\,225$ muestras suele destruir el alineamiento contrastivo preentrenado (*catastrophic forgetting*) y disparar el sobreajuste. Un VLM cuantizado es una excelente extensión futura, pero no invalida el núcleo de nuestro aporte: la gobernanza HITL y la auditoría de atajos.

### 3. ¿Por qué `concat` tenía peor FPR en `0.5` (`0.3924`) que `text_only` (`0.3122`), cuando se supone que añadir visión ayuda?
> Porque a umbral fijo $\tau = 0.5$ dos modelos operan en puntos de sensibilidad (*recall*) distintos: `text_only` era muy conservador y apenas predecía odio (`F1 = 0.4529`), así que bloqueaba pocos *confounders* simplemente porque casi no bloqueaba nada. Al igualar todos los modelos al mismo `60 %` de detección de odio ($\text{TPR}=0.60$), `text_only` se dispara a `0.5738` de falsos positivos en *confounders* —el peor de todos—, mientras que las variantes CLIP bajan hasta `0.3586` (`0.3291` tras aumento contrafactual). Ese hallazgo demostró por qué $\tau=0.5$ es engañoso en seguridad multimodal.

### 4. ¿Por qué bajó vuestro AUROC de `0.7241` a `0.6842`? ¿Significa que vuestro modelo empeoró?
> No empeoró el modelo: se eliminó un sesgo de evaluación (*data leakage*). En la fase exploratoria inicial elegíamos la mejor época mirando directamente `dev`, que solo tiene 500 muestras, lo que inflaba artificialmente el AUROC en unos 4 puntos (`+0.0399`). Al migrar al protocolo limpio `85/15` dentro de `train` —donde época, calibración $T$ y selección de variantes se deciden sin tocar `dev`— reportamos la generalización real honesta (`0.6842` base y `0.6924` tras aumento contrafactual), y CLIP sigue venciendo significativamente al texto (`+0.059`, `p_joint = 0.015`).

### 5. Si `clip_interaction` y `clip_concat` empatan en AUROC sin fuga (`0.6842` vs. `0.6846`), ¿para qué añadir Hadamard y $|\mathbf{v}-\mathbf{t}|$?
> En el protocolo sin fuga antes del aumento sintético somos completamente transparentes: empatan en AUROC (`p_Holm = 1.0`). Sin embargo, en cuanto introducimos pares contrafactuales en entrenamiento (`+Synth`), `clip_interaction` explota mejor esa supervisión: sube su AUROC humano a `0.6924` (frente a `0.6863` de `clip_concat`), eleva su dependencia visual $\Delta_{\text{vis}}$ hasta `0.2332` (frente a `0.1646`) y baja el `FPR@60` humano de `0.4093` a `0.3333` (`-7.6` pp frente a `-2.1` pp en `clip_concat`). Además, al combinarla con `Modality Dropout 0.35` + `Label Smoothing 0.05`, es la única variante que supera los `4/4` contrastes HITL en el banco ampliado $N=500$.

### 6. ¿Qué diferencia hay exactamente entre `Modality Dropout` y `MC-Dropout`? ¿No hacen ambos "apagar neuronas"?
> Aunque ambos aplican máscaras aleatorias de Bernoulli, actúan en fases, niveles y objetivos completamente distintos. `Modality Dropout` solo actúa **en entrenamiento** y apaga **todo el vector textual** con probabilidad `0.35` para romper la dependencia exclusiva del texto (regularización anti-atajo). `MC-Dropout`, en cambio, solo se activa **en inferencia** sobre el `nn.Dropout(0.3)` interno del clasificador MLP durante $K=5$ pasadas *forward* sobre el mismo meme para aproximar la varianza epistémica bayesiana $\sigma^2_{\text{MC}}$ y decidir si derivar a un humano.

### 7. ¿Cómo garantizáis que los contrafactuales sintéticos (`800` en train, `500` en dev) no introducen *data leakage* ni son trivialmente separables?
> Aplicamos tres barreras verificadas con `assert` en `generate_synthetic_confounders.py`. Primero, `train_synth` sale exclusivamente de `train_85` bloqueando índices de `val_15` y cualquier cadena textual normalizada presente en `val_15` o `dev` (lo que elimina de raíz los **103 textos compartidos** de fábrica entre `train` y `dev`). Segundo, `dev_synth_stress` usa solo muestras de `dev` y se reporta siempre separado del benchmark humano `dev_human_79`. Y tercero, para evitar atajos por similitud nula, equilibramos `50 %` pares ortogonales y `50 %` pares de superficie plausible (cuantil `[0.45, 0.85]` de $\cos(\hat{\mathbf{e}}_V, \hat{\mathbf{e}}_T)$), exigiendo siempre $\cos_{vv} < 0.45$ respecto a la foto de odio original.

### 8. Si un meme es discurso de odio puro solo por el texto (con un fondo neutro), ¿no penalizaría injustamente el `SelectiveSafetyRouter` al ver $\Delta_{\text{vis}}$ bajo?
> Excelente observación, y precisamente por eso el router **no absuelve** el meme (`ALLOW`), sino que lo deriva a **`FLAG_FOR_HUMAN_REVIEW`**. Un meme cuyo texto aislado ya es odio explícito sobre un fondo neutro se comporta igual que un atajo léxico desde el punto de vista de sensibilidad visual; escalarlo al moderador humano (dentro de nuestro presupuesto del `15 %`) garantiza que un humano confirme el bloqueo si es odio explícito y absuelva el contenido si era un *benign confounder*. En términos de seguridad asimétrica ($\lambda = 20$), ese comportamiento es exactamente el deseado.

### 9. ¿Por qué sustituir la imagen por el vector cero ($\mathbf{v} \leftarrow \mathbf{0}$) en $\Delta_{\text{vis}}$? ¿No es un vector fuera de distribución (*OOD*)?
> Es una buena pregunta metodológica: poner a cero un embedding es una aproximación contrafactual rápida y libre de gradientes que funciona bien porque `LayerNorm` y la proyección `proj_clip_img` mapean $\mathbf{0}$ a un estado neutro constante (el sesgo $\mathbf{b}_V$). Lo verificamos empíricamente de dos formas: en las curvas *Risk-Coverage* reduce de forma monótona y significativa el `FPR_conf` (`8/8` contrastes humanos, `4/4` en $N=500$), y en la auditoría de *red teaming* sobre 50 memes sin imagen logró `0/50` bloqueos autónomos. Como mejora futura, compararlo con el embedding medio empírico $\bar{\mathbf{v}}$ de `train_85` sería una extensión directa.

### 10. ¿Los coeficientes `(10, 0.3, 0.25)` de $u_{\text{diag}}$ y el coste $\lambda = 20$ se ajustaron mirando `dev`?
> No, los coeficientes de $u_{\text{diag}}$ se fijaron **a priori** por equilibrio de escalas sin optimización sobre `dev`: como $\sigma^2_{\text{MC}}$ es del orden de $10^{-2}$, multiplicarlo por `10` lo coloca en el rango $[0, 0.25]$ igual que la penalización de atajo $\max(0, 0.25 - \Delta_{\text{vis}})$, mientras `0.3` da un peso secundario a la incertidumbre clásica. Respecto a $\lambda$, precisamente porque depende de la política de negocio de cada plataforma, no fijamos un solo valor sino que reportamos el análisis de sensibilidad completo para $\lambda \in \{10, 20, 50\}$: en $\lambda=10$ el ahorro no es significativo, en $\lambda=20$ el óptimo es `85 %` automático (`-25.8 %` de coste) y en $\lambda=50$ alcanza el tope presupuestario del `70 %`.

### 11. ¿Por qué complicar la evaluación con Bootstrap conjunto + Holm-Bonferroni en vez de dar media $\pm$ desviación estándar?
> Porque con solo 79 *confounders* y 3 semillas, una media $\pm$ desviación estándar o un bootstrap clásico de datos da falsa sensación de significación. Lo demostramos con un caso real del propio proyecto: al comparar `F_md0.35_ls0.05` con el baseline en F1, el bootstrap solo sobre datos daba `p = 0.001` (aparentemente muy significativo), pero al propagar la variabilidad entre las 3 semillas subió a `p_joint = 0.244` y con Holm-Bonferroni a `1.000`. Gracias a ese doble filtro sabemos que lo que sí declaramos significativo —el `8/8` y `4/4` del enrutador HITL y la superioridad sobre `text_only`— aguanta la revisión estadística más exigente.

### 12. Si tuvieras 6 meses más para continuar este proyecto, ¿qué mejorarías primero?
> Atacaríamos directamente las tres limitaciones principales documentadas en el artículo: primero, sustituir la recombinación en espacio de embeddings de los contrafactuales sintéticos por **edición generativa controlada en espacio de píxel** (p. ej. *inpainting* guiado) para acercar aún más el dominio sintético al humano; segundo, abordar el *shift* de distribución entre `val_15` (`AUROC ~0.79`) y `dev` (`~0.69`) mediante calibración dependiente de subgrupo o *conformal prediction*; y tercero, evaluar si el `SelectiveSafetyRouter` mantiene sus ganancias al escalar el *backbone* a CLIP ViT-L/14 o a un VLM ligero cuantizado en 4 bits.
