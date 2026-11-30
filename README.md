# Aceleración Vectorizada de Regresión Lineal en el Navegador mediante WebGPU Nativo (WGSL)

**Autora:** Cynthia Roldán Castillo (`cynthia.rc@gamadero.tecnm.mx`)  
**Institución:** Maestría en Inteligencia Artificial — Tecnológico Nacional de México (TecNM) / Instituto Tecnológico de Gustavo A. Madero  

---

## Descripción General

Este repositorio contiene la implementación nativa, el marco de evaluación comparativa (*benchmarking*) y el artículo científico en formato **Springer LNCS** de un motor de **Regresión Lineal Múltiple vectorizado** ejecutado directamente en el navegador web mediante **WebGPU** y **WGSL** (*WebGPU Shading Language*), entrenado con Descenso de Gradiente por Lotes (*Batch Gradient Descent*) en precisión simple (`fp32`).

El rendimiento, sobrecarga de transferencia ($\text{CPU} \to \text{GPU}$) y exactitud numérica ($\text{MSE}$ y $R^2$) se contrastan contra **TensorFlow.js** (backend WebGL) y **Python/NumPy** (CPU), utilizando escenarios sintéticos controlados ($N \in [10^3, 10^6]$, $D \in [10, 100]$) y dos conjuntos de datos reales:
- **Bike Sharing Demand** ($17,379 \times 6$): pronóstico operativo de demanda en sistemas de bicicletas públicas (análogo a ECOBICI en Ciudad de México).
- **Online News Popularity** ($39,644 \times 59$): analítica predictiva de popularidad en contenidos digitales de alta dimensionalidad.

---

## Estructura del Proyecto

```text
Proyecto Final/
├── paper/
│   ├── articulo_lncs.typ         # Código fuente del artículo científico (estilo Springer LNCS)
│   ├── articulo_lncs.pdf         # Artículo compilado listo para entrega
│   ├── referencias.bib           # Bibliografía en formato BibTeX (16 referencias)
│   └── figuras/
│       ├── fig1_escalabilidad.png
│       ├── fig2_speedup_overhead.png
│       └── fig3_convergencia_mse.png
├── python/
│   ├── benchmark_python.py       # Benchmark en CPU (NumPy fp32) y preprocesamiento de datasets
│   ├── generar_graficas.py       # Generación de figuras científicas a 300 DPI (Matplotlib)
│   └── resultados_cpu.csv        # Métricas experimentales obtenidas en CPU
├── web/
│   ├── index.html                # Interfaz interactiva de benchmarking en navegador
│   ├── app.js                    # Orquestación WebGPU, gestión de GPUBuffer y baseline TF.js
│   ├── shaders.wgsl              # Compute shaders paralelos (compute_errors y update_weights)
│   └── data/                     # Conjuntos de datos reales estandarizados en binario Float32
└── README.md
```

---

## Requisitos e Instrucciones de Ejecución

### 1. Preparación de Datos y Benchmark en CPU (Python)
Requiere Python 3.10+ con `numpy`, `pandas`, `scikit-learn` y `matplotlib`. Desde la raíz del proyecto:

```powershell
cd python
python benchmark_python.py
python generar_graficas.py
```

Este proceso genera `resultados_cpu.csv`, exporta los arreglos binarios en `web/data/` y guarda las tres gráficas en `paper/figuras/`.

### 2. Ejecución del Motor WebGPU en Navegador
Requiere un navegador compatible con la API **WebGPU** (Google Chrome 113+ o Microsoft Edge 113+) servido mediante HTTP local (por ejemplo, la extensión *Live Server* de VS Code o `python -m http.server`):

```powershell
cd web
python -m http.server 5500
```

Abrir `http://localhost:5500/index.html` y seleccionar el escenario deseado (o ejecutar la suite completa) para comparar **WebGPU Nativo (WGSL)** frente a **TensorFlow.js (WebGL)**.

### 3. Compilación del Artículo Científico (Typst)
Con **Typst CLI** o la extensión **Tinymist Typst** en VS Code:

```powershell
typst compile paper/articulo_lncs.typ paper/articulo_lncs.pdf
```