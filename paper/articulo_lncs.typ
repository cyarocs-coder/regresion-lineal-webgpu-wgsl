// Configuración tipográfica estilo Springer LNCS (Lecture Notes in Computer Science)
#set page(
  paper: "a4",
  margin: (top: 3.1cm, bottom: 3.1cm, left: 3.3cm, right: 3.3cm),
  numbering: "1",
)
#set text(font: "New Computer Modern", size: 10pt, lang: "es")
#set par(justify: true, leading: 0.62em, first-line-indent: 1.2em)
#set heading(numbering: "1.1")

#show heading.where(level: 1): it => block(above: 1.4em, below: 0.8em)[
  #set text(size: 12pt, weight: "bold")
  #it
]
#show heading.where(level: 2): it => block(above: 1.1em, below: 0.6em)[
  #set text(size: 10.5pt, weight: "bold")
  #it
]

// Título, Autora, Filiación, Resumen Estructurado y Palabras Clave
#align(center)[
  #text(size: 14pt, weight: "bold")[
    Implementación Vectorizada de Regresión Lineal en WebGPU (WGSL): Aceleración Nativa en el Navegador y Evaluación frente a TensorFlow
  ]
  #v(0.8em)
  #text(size: 10.5pt, weight: "semibold")[Cynthia Roldán Castillo]
  #v(0.3em)
  #text(size: 9pt, style: "italic")[
    Maestría en Inteligencia Artificial, Tecnológico Nacional de México (TecNM) / Instituto Tecnológico de Gustavo A. Madero, Ciudad de México, México \
    #link("mailto:cynthia.rc@gamadero.tecnm.mx")
  ]
]

#v(0.8em)
#pad(left: 1.1cm, right: 1.1cm)[
  #text(size: 9pt)[
    *Resumen.* La ejecución de algoritmos de aprendizaje automático directamente en el navegador web (*Edge AI* en cliente ligero) permite procesar información localmente con latencia nula de red y sin transferir datos sensibles a servidores externos. Sin embargo, los marcos tradicionales basados en WebGL introducen sobrecarga (*overhead*) significativa al mapear operaciones algebraicas sobre texturas gráficas. En este artículo se diseña, implementa y evalúa desde cero un motor de Regresión Lineal Múltiple vectorizado utilizando *compute shaders* nativos en WebGPU y *WebGPU Shading Language* (WGSL), entrenado mediante Descenso de Gradiente por Lotes (*Batch Gradient Descent*) en precisión simple (`fp32`). La arquitectura desacopla el cálculo de residuales y la reducción paralela de gradientes en dos pases de cómputo sincronizados mediante memoria compartida de grupo (*workgroup memory*). Se contrasta su rendimiento frente a TensorFlow.js (backend WebGL) y ejecución nativa en Python CPU (NumPy/BLAS) sobre escenarios sintéticos controlados ($N in [10^3, 10^6]$, $D in [10, 100]$) y dos conjuntos de datos reales: *Bike Sharing Demand* ($17,379 times 6$) y *Online News Popularity* ($39,644 times 59$). Los resultados en una GPU integrada Intel UHD Graphics (Gen-9) confirman paridad numérica exacta en Error Cuadrático Medio (MSE) y $R^2$ hasta el sexto decimal, alcanzando aceleraciones (*speedup*) de $2.26 times$ hasta $62.14 times$ frente a TensorFlow.js ($33.28 times$ en movilidad urbana y $5.05 times$ en analítica digital), caracterizando además el punto de quiebre (*break-even point*) y el límite físico de $128" MB"$ por búfer de almacenamiento en hardware integrado.

    *Palabras clave:* WebGPU · WGSL · Regresión Lineal Vectorizada · Computación Paralela en Navegador · Edge Machine Learning · GPGPU.
  ]
]
#v(0.8em)

= Introducción

El paradigma de la Inteligencia Artificial en el borde (*Edge AI*) busca ejecutar el preprocesamiento, entrenamiento e inferencia de modelos directamente en los dispositivos finales del usuario en lugar de depender de servidores centralizados en la nube @shi2016edge @zhou2019edge. Dentro de este ecosistema, el navegador web ofrece un entorno de ejecución universal, multiplataforma y aislado (*sandboxed*) que elimina barreras de instalación y garantiza la privacidad de los datos locales. Sus aplicaciones abarcan desde el pronóstico descentralizado de demanda en sistemas urbanos de bicicletas compartidas —como ECOBICI en la Ciudad de México, donde anticipar la demanda horaria evita estaciones vacías o saturadas— hasta la analítica predictiva de contenidos digitales en tiempo real.

A pesar de estas ventajas, alcanzar un rendimiento cercano al nativo para cómputo de propósito general en GPU (GPGPU) dentro del navegador ha estado históricamente limitado por APIs orientadas a gráficos @owens2008gpu. Bibliotecas consolidadas como TensorFlow.js recurren principalmente a WebGL, obligando a empaquetar tensores numéricos en texturas RGBA bidimensionales y ejecutarlos mediante *shaders* de vértices y fragmentos @smilkov2019tensorflow @ma2019moving. Esta abstracción penaliza el entrenamiento iterativo debido al costo de compilación de *shaders*, la sincronización de llamadas de dibujo (*draw calls*) y la ausencia de memoria compartida explícita entre hilos.

Para superar estas limitaciones arquitectónicas, el consorcio W3C estandarizó la API WebGPU junto con su lenguaje de sombreado WGSL @w3c_webgpu_2024 @w3c_wgsl_2024. WebGPU expone de forma nativa primitivas modernas de cómputo paralelo —tuberías de cómputo dedicadas (*Compute Pipelines*), búferes lineales de almacenamiento de lectura/escritura, barreras explícitas de sincronización y memoria compartida por grupo de trabajo— equiparables a APIs nativas como CUDA y Vulkan @nickolls2008scalable @jia2024webgpu_ml.

Las contribuciones principales de este trabajo son tres:
+ *Motor Nativo WGSL sin Dependencias:* Se diseña e implementa un solucionador vectorizado de Descenso de Gradiente por Lotes para Regresión Lineal Múltiple directamente en WebGPU/WGSL sin librerías externas de aprendizaje automático.
+ *Arquitectura de Reducción Paralela en Dos Pases:* Se formula un flujo libre de condiciones de carrera que combina recorrido con zancada (*grid-stride loop*) en memoria global con reducciones en árbol binario sobre memoria compartida `var<workgroup>`.
+ *Caracterización Empírica de Escalabilidad y Hardware:* Se evalúa WebGPU frente a TensorFlow.js y Python CPU en datos sintéticos y reales, cuantificando el tiempo de calentamiento (*warm-up*), la transferencia $"CPU" -> "GPU"$, el punto de quiebre (*break-even point*) y los límites de búfer en GPUs integradas.

= Trabajo Relacionado

Los primeros esfuerzos para trasladar modelos estadísticos y redes neuronales al navegador se apoyaron en asm.js, instrucciones SIMD de WebAssembly (Wasm) y *shaders* de fragmentos en WebGL @ma2019moving. TensorFlow.js consolidó el estándar práctico para aprendizaje automático en la web al ofrecer ejecución unificada sobre CPU, Wasm y WebGL @smilkov2019tensorflow, complementando marcos tradicionales de servidor como TensorFlow @abadi2016tensorflow y PyTorch @paszke2019pytorch. No obstante, estudios empíricos de Ma et al. @ma2019moving y Jia et al. @jia2024webgpu_ml demuestran que WebGL sufre una elevada latencia de despacho por invocación de kernel, haciendo que algoritmos iterativos de optimización queden limitados por la sobrecarga de la API gráfica más que por la capacidad aritmética del silicio.

Con la adopción de WebGPU @w3c_webgpu_2024, investigaciones recientes han analizado el desempeño de *compute shaders* nativos para inferencia en navegador. Jia et al. @jia2024webgpu_ml caracterizaron tuberías de inferencia en WebGPU, destacando reducciones sustanciales en latencia de lanzamiento frente a WebGL, junto con una alta sensibilidad a la coalescencia de memoria y a los límites de enlace de búferes. Paralelamente, la literatura clásica de GPGPU estableció patrones óptimos de reducción paralela empleando memoria compartida y saltos en potencias de dos para evitar conflictos de banco y contención atómica global @harris2007optimizing @owens2008gpu. El presente estudio extiende estos principios hacia el entrenamiento iterativo completo en cliente ligero, evaluando dinámica de convergencia, paridad numérica en `fp32` y umbrales de rentabilidad computacional.

= Arquitectura de Regresión Lineal Vectorizada en WebGPU

== Formulación Matemática del Descenso de Gradiente

Sea $bold(X) in bb(R)^(N times (D+1))$ la matriz de diseño aumentada compuesta por $N$ instancias y $D$ características estandarizadas precedidas por una columna de unos ($X_(i,0) = 1$) para absorber el término de sesgo $theta_0$, y sea $bold(y) in bb(R)^N$ el vector objetivo. Bajo aritmética de punto flotante de precisión simple (`fp32`), la hipótesis lineal se define como $hat(bold(y)) = bold(X)bold(theta)$, parametrizada por $bold(theta) in bb(R)^(D+1)$.

El objetivo es minimizar la función de pérdida de Error Cuadrático Medio (MSE):

$ J(bold(theta)) = 1/N norm(bold(X)bold(theta) - bold(y))_2^2 = 1/N sum_(i=0)^(N-1) (bold(x)_i^top bold(theta) - y_i)^2 $

Calculando el gradiente analítico respecto al vector de parámetros $bold(theta)$ se obtiene la regla de actualización vectorizada del Descenso de Gradiente por Lotes en la época $t$ con tasa de aprendizaje $alpha$:

$ nabla_(bold(theta)) J(bold(theta)) = 2/N bold(X)^top (bold(X)bold(theta) - bold(y)), quad bold(theta)^((t+1)) = bold(theta)^((t)) - alpha/N bold(X)^top (bold(X)bold(theta)^((t)) - bold(y)) $

donde el factor escalar $2$ se absorbe dentro de la tasa efectiva $alpha = 0.1$ en todos los motores evaluados para garantizar trayectorias de optimización idénticas.

== Diseño de Compute Shaders en WGSL y Jerarquía de Memoria

Calcular directamente $bold(X)^top bold(e)$ (siendo $bold(e) = hat(bold(y)) - bold(y)$ el vector de residuales) en un único pase de GPU exigiría escrituras concurrentes sobre las $D+1$ entradas de $nabla_(bold(theta)) J$, provocando contención atómica en memoria global. Para evitar condiciones de carrera y maximizar la ocupación de las unidades de ejecución, cada época se desacopla en dos *compute passes* sincronizados dentro de un `GPUCommandEncoder`:

+ *Pase 1 — Predicción Adelante y Residuales (`compute_errors`):* Despacha $ceil(N / 256)$ grupos de trabajo con `@workgroup_size(256, 1, 1)`. Cada hilo $i = "global_invocation_id.x"$ verifica límites ($i < N$), calcula el producto punto $hat(y)_i = sum_(j=0)^D X_(i,j) theta_j$ leyendo el búfer uniforme de pesos y escribe el error $e_i = hat(y)_i - y_i$ en un búfer lineal `storage` (`errors_buf`).
+ *Pase 2 — Reducción Paralela de Gradientes en Memoria Compartida (`update_weights`):* Despacha exactamente $D + 1$ grupos de trabajo (un grupo por cada característica $j = "workgroup_id.x"$), instanciando un arreglo rápido en chip `var<workgroup> shared_sum: array<f32, 256>`. Dentro del grupo $j$, cada hilo local $l = "local_invocation_id.x"$ recorre las $N$ filas mediante un bucle con zancada (*grid-stride loop*: $i = l, l + 256, l + 512, dots$) acumulando sumas parciales $sum X_(i,j) e_i$. Tras sincronizar con `workgroupBarrier()`, los hilos ejecutan una reducción logarítmica en árbol binario sobre memoria compartida (`stride = 128, 64, ..., 1`) @harris2007optimizing. Finalmente, el hilo $l = 0$ actualiza el parámetro correspondiente mediante $theta_j <- theta_j - (alpha / N) dot "shared_sum"[0]$.

== Orquestación en el Host y Gestión de Búferes

El código anfitrión en JavaScript gestiona explícitamente búferes `GPUBuffer` alineados a bloques de 16 bytes (estructura `UniformParams` con $N$, $D+1$ y $alpha$). Las matrices $bold(X)$ y vectores $bold(y)$ se transfieren una sola vez desde la memoria RAM hacia búferes `STORAGE | COPY_DST` en GPU antes de la primera época mediante `device.queue.writeBuffer()`. Durante el entrenamiento, cada época envía su búfer de comandos y espera su finalización con `device.queue.onSubmittedWorkDone()`, evitando reinicios del controlador gráfico por *Timeout Detection and Recovery* (TDR) y aislando con precisión el tiempo neto de cómputo frente a la transferencia inicial $"CPU" -> "GPU"$.

= Configuración Experimental y Evaluación

== Entorno de Hardware y Software

Todos los experimentos se ejecutaron en una misma estación física equipada con procesador Intel Core i5-10310U (4 núcleos físicos, 8 hilos, hasta 4.40 GHz), 16 GB de memoria RAM DDR4 y GPU integrada Intel UHD Graphics (Gen-9, 24 unidades de ejecución) bajo Windows 11 (64 bits) y Google Chrome con WebGPU nativo habilitado. Se evaluaron tres implementaciones bajo precisión `fp32`, pesos iniciales nulos $bold(theta)^((0)) = bold(0)$, tasa de aprendizaje $alpha = 0.1$ y $E = 100$ épocas fijas:
- *Propuesta — WebGPU Nativo (WGSL):* Tubería propia de dos *compute shaders* sin dependencias externas de aprendizaje automático.
- *Baseline 1 — TensorFlow.js (v4.20.0):* Ejecución en navegador sobre backend WebGL mediante operaciones matriciales `tf.matMul` dentro de bloques `tf.tidy()` @smilkov2019tensorflow.
- *Baseline 2 — Python CPU (NumPy / BLAS):* Ejecución nativa en el procesador anfitrión mediante álgebra lineal vectorizada en `float32` (`X @ theta` y `X.T @ err`) @harris2020array.

== Conjuntos de Datos Sintéticos y Reales

Para evaluar la escalabilidad tanto en número de registros $N$ como en dimensionalidad $D$, se generaron seis conjuntos sintéticos controlados ($N in {10^3, 10^4, 10^5, 10^6\}$, $D in {10, 50, 100\}$) a partir de parámetros conocidos perturbados con ruido gaussiano $epsilon tilde cal(N)(0, 0.05^2)$. Adicionalmente, se evaluaron dos conjuntos públicos de UCI/OpenML estandarizados mediante puntuación $Z$ ($mu = 0, sigma = 1$):
+ *Bike Sharing Demand* ($N = 17,379, D = 6$): Registros horarios de demanda de bicicletas públicas correlacionados con variables meteorológicas y temporales @fanaee2014event, modelando el balanceo operativo de sistemas urbanos.
+ *Online News Popularity* ($N = 39,644, D = 59$): Atributos léxicos y de contenido digital de alta dimensionalidad para predecir la popularidad transformada $log(1 + y)$ @fernandes2015proactive.

== Resultados Cuantitativos y Convergencia Numérica

La Tabla 1 presenta el tiempo promedio por época a lo largo de $100$ épocas, el factor de aceleración $S = T_"TFJS" / T_"WebGPU"$ y las métricas finales de ajuste ("MSE" y $R^2$).

#figure(
  table(
    columns: (2.2fr, 1.4fr, 1.1fr, 1.1fr, 1fr, 1.1fr, 1.5fr),
    align: (left, right, right, right, right, right, right),
    stroke: 0.5pt + luma(160),
    fill: (x, y) => if y == 0 { luma(235) } else { none },
    [*Dataset / Escenario*], [*$N times D$*], [*WebGPU (ms/ép)*], [*TF.js (ms/ép)*], [*CPU (ms/ép)*], [*Speedup $S$*], [*MSE / $R^2$*],
    [Sintético $10^3 times 10$], [$1,000 times 10$], [0.0900], [5.5930], [0.0164], [*62.14$times$*], [0.00278 / 0.9986],
    [Sintético $10^4 times 10$], [$10,000 times 10$], [0.1630], [4.6950], [0.0729], [*28.80$times$*], [0.00305 / 0.9984],
    [Sintético $10^5 times 10$], [$100,000 times 10$], [0.8410], [7.6840], [0.7857], [*9.14$times$*], [0.00293 / 0.9984],
    [Sintético $10^5 times 50$], [$100,000 times 50$], [11.7350], [33.7270], [6.9517], [*2.87$times$*], [0.01178 / 0.9987],
    [Sintético $10^5 times 100$], [$100,000 times 100$], [31.7320], [71.8690], [8.1239], [*2.26$times$*], [0.02254 / 0.9988],
    [Bike Sharing (Real)], [$17,379 times 6$], [0.2570], [8.5540], [0.0547], [*33.28$times$*], [0.66551 / 0.3345],
    [Online News (Real)], [$39,644 times 59$], [4.9880], [25.1850], [0.8689], [*5.05$times$*], [0.87813 / 0.1219],
  ),
  caption: [Latencia promedio por época ($E = 100$, `fp32`), aceleración sobre TensorFlow.js y métricas finales de bondad de ajuste en Intel UHD Graphics.]
)

Como muestra la Figura 1, WebGPU nativo supera sistemáticamente a TensorFlow.js en todas las escalas evaluadas. En cargas pequeñas y medianas ($N <= 10^4$), WebGPU reduce la latencia por época de $5.59" ms"$ a $0.09" ms"$ ($62.14 times$ de aceleración) y alcanza $0.2570" ms/época"$ en *Bike Sharing Demand* ($33.28 times$ más rápido que WebGL).

#figure(
  image("figuras/fig1_escalabilidad.png", width: 95%),
  caption: [Escalabilidad de la latencia por época (escala logarítmica) al incrementar el volumen de instancias $N$ y la dimensionalidad $D$.]
)

La Figura 2 ilustra la distribución del *speedup* obtenido frente a TensorFlow.js junto con la proporción entre la transferencia inicial de memoria $"CPU" -> "GPU"$ y el tiempo acumulado de cómputo en GPU durante $100$ épocas.

#figure(
  image("figuras/fig2_speedup_overhead.png", width: 98%),
  caption: [Izquierda: factor de aceleración ($S$) de WebGPU frente a TensorFlow.js. Derecha: costo de transferencia host-dispositivo frente al cómputo neto en 100 épocas.]
)

Asimismo, la Figura 3 confirma la paridad numérica estricta entre motores: las trayectorias de convergencia del MSE en `fp32` para WebGPU, TensorFlow.js y Python CPU se superponen de forma idéntica a lo largo de las $100$ épocas, convergiendo a $"MSE" = 0.665510$ ($R^2 = 0.33449$) en *Bike Sharing Demand* y $"MSE" = 0.878130$ ($R^2 = 0.12187$) en *Online News Popularity* @ruder2016overview.

#figure(
  image("figuras/fig3_convergencia_mse.png", width: 98%),
  caption: [Curvas de convergencia del MSE durante 100 épocas confirmando paridad numérica exacta en `fp32` entre WebGPU (WGSL), TensorFlow.js y Python CPU.]
)

= Discusión

== Dinámica de Aceleración y Coalescencia de Memoria

La elevada aceleración obtenida sobre TensorFlow.js ($28.80 times$--$62.14 times$ para $D <= 10$) se explica por la eliminación de la sobrecarga de *framebuffers* y texturas intermedias propias de WebGL. Mientras TensorFlow.js despacha múltiples llamadas gráficas por paso de gradiente, nuestra tubería WGSL ejecuta únicamente dos pases de cómputo ligeros por época apoyados en memoria compartida dentro del chip.

Al incrementar la dimensionalidad a $D = 50$ y $D = 100$, la ventaja relativa se modera a $2.87 times$ y $2.26 times$, respectivamente. Este fenómeno responde al patrón de acceso a memoria en el Pase 2 (`update_weights`): dado que la matriz $bold(X)$ se almacena por filas (*row-major*), los hilos del grupo $j$ saltan entre filas con una zancada de $D + 1$ flotantes ($404" bytes"$ cuando $D = 100$), reduciendo la eficiencia de coalescencia en las líneas de caché L1/L2 de la GPU integrada.

== Punto de Quiebre (Break-Even Point) y Límites de Hardware

El análisis conjunto de inicialización y transferencia permite identificar con precisión el *punto de quiebre* a partir del cual el cómputo en GPU amortiza la latencia de envío de datos:
- *Calentamiento de Shaders (Warm-up):* La compilación inicial del módulo WGSL toma $approx 132.4" ms"$ en frío, descendiendo a $14$--$28" ms"$ en ejecuciones posteriores gracias al caché persistente de *pipelines* de Chromium.
- *Amortización de Transferencia y Punto de Quiebre:* En *Bike Sharing Demand* (matriz de $486" KB"$), la transferencia $"CPU" -> "GPU"$ consume $5.20" ms"$ frente a $25.70" ms"$ de cómputo en 100 épocas ($30.90" ms"$ totales), superando a TensorFlow.js ($855.40" ms"$) desde apenas $E >= 2$ épocas. Al contrastar contra rutinas BLAS nativas en CPU sobre una arquitectura integrada que comparte la memoria DRAM con el procesador, WebGPU alcanza paridad de cómputo bruto alrededor de $N approx 10^5, D = 10$ ($0.841" ms"$ vs. $0.786" ms/época"$), estableciendo $N >= 10^5$ (o cualquier despliegue web que requiera cero instalación local en el cliente) como el umbral operativo de rentabilidad.
- *Límite de Búfer de 128 MB en WebGPU:* Escalar al escenario extremo de $N = 10^6, D = 50$ demanda $1,000,000 times 51 times 4" bytes" = 204" MB"$ en un único búfer `storage`, superando el límite predeterminado `maxStorageBufferBindingSize` de $128" MB"$ ($134,217,728" bytes"$) en hardware Intel Gen-9 salvo que se negocie explícitamente mediante `requiredLimits` o se particione el entrenamiento mediante *mini-batches*.

= Conclusiones y Trabajo Futuro

Se demostró que un motor nativo de Regresión Lineal Múltiple sin dependencias externas implementado en WebGPU y WGSL alcanza paridad numérica exacta en `fp32` frente a bibliotecas establecidas, acelerando el entrenamiento en el navegador entre $2.26 times$ y $62.14 times$ respecto a TensorFlow.js. La validación tanto en mallas sintéticas como en problemas reales de movilidad urbana (*Bike Sharing Demand*, $33.28 times$) y analítica digital (*Online News Popularity*, $5.05 times$) confirma su viabilidad práctica para analítica descentralizada en el cliente.

Como líneas de trabajo futuro se plantean tres mejoras arquitectónicas: (i) almacenar la matriz $bold(X)$ en orden por columnas (*column-major*) para lograr lecturas coalescentes con salto unitario durante el Pase 2 en alta dimensionalidad ($D >= 50$), (ii) incorporar descenso de gradiente por *mini-batches* para superar el límite de búfer único en conjuntos de millones de filas, y (iii) extender los kernels WGSL hacia Regresión Logística y Perceptrones Multicapa (MLP) con funciones de activación fusionadas.

#bibliography("referencias.bib", title: "Referencias", style: "springer-lecture-notes-in-computer-science")