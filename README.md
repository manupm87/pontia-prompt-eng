# Ejercicio 2 — Pipeline de 2 LLMs sobre reseñas de videojuegos

Extracción de información estructurada a partir de reseñas de videojuegos
(`videogames_reviews.csv`) mediante **Prompt Engineering** y un **pipeline de dos
pasos con LLMs** ejecutado **en local** (HuggingFace + LangChain), en lugar de un
único análisis directo. La idea clave es dividir una tarea compleja en subtareas
simples: los modelos rinden mejor haciendo *una cosa a la vez*.

## ¿Qué hace el notebook?

`Ejercicio 2.ipynb`, en orden:

1. **Carga y exploración** del dataset (20 000 reseñas: `Contenido`, `Valoración`,
   `Recomendado_binario`): forma, tipos, nulos y distribución de valoraciones.
2. **Preprocesamiento**: elimina nulos de `Contenido` y selecciona como muestra
   representativa las **100 reseñas más largas** (las más informativas); además
   quita duplicados exactos.
3. **Paso 1 — Filtrado (Qwen3-4B)**: clasifica cada reseña como *relevante* o
   *ruido* (spam, texto repetido, sin contenido evaluable) y descarta las irrelevantes.
4. **Paso 2 — Extracción (Qwen3.5-9B)**: sobre las reseñas relevantes extrae
   **6 campos estructurados** en JSON validado con Pydantic (juego, sentimiento,
   aspectos positivos, aspectos negativos, dificultad y recomendación). El resultado
   se guarda en `resultados_pipeline.csv`.
5. **Evaluación**: compara el campo `Recomendado` que infiere el LLM con la
   `Valoración` real como *sanity check* de extremo a extremo (accuracy, informe de
   clasificación y matriz de confusión). En la última ejecución: **~91 % de accuracy**.

Se usan **dos modelos de distinto tamaño** (uno por tarea) cargados de forma
**secuencial** para no agotar la VRAM: se carga el 4B → se filtra → se libera la
GPU → se carga el 9B. La justificación de cada decisión (modelos, tamaño de lote =
1 reseña por llamada, límites de hardware, por qué en local no hacen falta
`time.sleep()`, etc.) está escrita dentro del propio notebook.

## Requisitos

- **Python 3.10+**
- **GPU NVIDIA** con drivers CUDA (probado en una RTX 5090, 32 GB). Sin GPU los
  modelos correrían en CPU, pero sería muy lento.
- Jupyter (Notebook, JupyterLab o la extensión de VS Code).

## Instalación

```bash
# 1. Crear y activar un entorno virtual
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. Instalar PyTorch con el build de CUDA de TU GPU (NO usar el wheel por defecto)
#    Ejemplo para GPUs Blackwell (RTX 50xx), que necesitan CUDA 12.8+:
pip install torch --index-url https://download.pytorch.org/whl/cu130

# 3. Instalar el resto de dependencias
pip install -r requirements.txt
```

> **Importante:** `torch` se instala aparte a propósito. El wheel por defecto de
> PyPI puede no coincidir con tu versión de CUDA; usa el `--index-url` adecuado a tu
> GPU. En `requirements.txt` está comentado por este motivo.

La primera ejecución **descargará los modelos** (`Qwen/Qwen3-4B` y `Qwen/Qwen3.5-9B`)
desde HuggingFace de forma automática (varios GB). No se necesita API key para
modelos públicos; si tuvieras que usar uno privado, el token se puede cargar desde
un `.env` (`python-dotenv` ya está incluido).

## Ejecución

```bash
jupyter lab        # o: jupyter notebook
```

Abre `Ejercicio 2.ipynb` y ejecuta **Kernel → Restart & Run All**. El notebook
instala un par de dependencias ligeras adicionales en su primera celda de forma
idempotente. Al terminar generará `resultados_pipeline.csv` con la información
extraída.

## Contenido del repositorio

| Archivo | Descripción |
| --- | --- |
| `Ejercicio 2.ipynb` | Notebook con todo el pipeline (carga, exploración, preprocesado, paso 1, paso 2 y evaluación). |
| `videogames_reviews.csv` | Dataset de entrada (20 000 reseñas). |
| `requirements.txt` | Dependencias del proyecto. |
| `resultados_pipeline.csv` | Salida generada al ejecutar el notebook (no versionada). |
