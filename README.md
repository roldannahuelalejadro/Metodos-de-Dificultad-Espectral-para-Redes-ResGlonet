# Metodos de Dificultad Espectral para Redes ResGLOnet

Este repositorio documenta una investigacion progresiva sobre la dificultad de
objetivos espectrales en diseno inverso de thin films. El punto de partida es
una medida posterior, construida a partir de la poblacion final producida por
GloNet/ResGLOnet. El objetivo teorico es reemplazarla por una medida a priori
que dependa del target de reflectancia y de las condiciones fisicas del
sistema, sin requerir entrenamiento previo.

La investigacion recorre sensibilidad local, bases espectrales, dificultad
poblacional, validacion sobre 500 targets, Hamiltonianos diagonales y la
conexion entre acoplamientos no diagonales, TMM, BCH y no conmutatividad.

## Mapa del repositorio

- `src/modern_multiglonet/`: solver TMM, representacion de stacks, generadores
  y entrenamiento ResGLOnet.
- `notebooks/`: cuaderno de laboratorio ordenado cronologicamente por fases.
- `data/processed/results/`: tablas, configuraciones y figuras generadas por
  los experimentos. Los arreglos numericos pesados `.npy` y `.npz` se conservan
  localmente, pero no se publican en Git.
- `paper/theory_report/`: informe teorico extenso, fuente LaTeX, figuras y PDF.
- `reports/`: resumenes compactos y PDFs derivados.
- `docs/`: material historico y calculos auxiliares.

## Recorrido recomendado

1. Leer `reports/context_summary/resumen_contexto_resglonet.pdf` para una
   introduccion compacta.
2. Consultar `paper/theory_report/informe_teoria_dificultad_espectral.pdf` para
   el desarrollo completo.
3. Seguir los notebooks desde `fase_0_solver_fisico.ipynb` hasta
   `fase_4_2_bch_angulo_solver.ipynb` para reconstruir la evidencia numerica.

## Instalacion

```bash
python -m venv .venv
pip install -r requirements.txt
pip install -e .
```

Los notebooks estan preparados para localizar el paquete dentro de `src/` al
ejecutarse desde la raiz del repositorio o desde `notebooks/`.

## Estado de la investigacion

Los Hamiltonianos de dificultad son una direccion teorica en desarrollo, no
un resultado final cerrado. Los resultados empiricos permiten afirmar que la
firma modal contiene informacion predictiva, pero tambien muestran que una
penalizacion DCT puramente frecuencial no captura por si sola demandas globales
como reflectancia alta, ancha y plana.
