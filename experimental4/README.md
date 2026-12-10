# experimental4 — octree CUDA con el mallado inicial de MixedOcTree

El proyecto base y MixedOcTree (`external/MixedOcTree`) no generan las mismas
mallas: el base parte de **un cubo raíz** del tamaño del lado mayor de la malla,
mientras que MixedOcTree parte de una **grilla de cubos raíz** del tamaño del lado
menor (× 1,01). Por eso sus cubos nunca coinciden y comparar tiempos entre ambos
no era justo.

Esta variante implementa en GPU **la misma lógica de octree que MixedOcTree**
(la parte que termina en su archivo `.oct`, antes de los templates de malla
mixta). El resultado es **idéntico hoja por hoja**: misma caja, mismo nivel y
misma lista de triángulos intersectados en cada octante. Así se puede medir el
tiempo de ambos sobre exactamente el mismo trabajo.

---

## Uso

Desde esta carpeta (Linux/WSL; `nvcc` y `g++`; `ARCH=sm_89` por defecto):

```bash
make                                   # compila ./octree_mixed y build/compare_oct
make run LEVEL=7                       # adaptativo (equivale a mesher_roi -s 7)
make run LEVEL=6 MODE=uniform          # uniforme  (equivale a mesher_roi -a 6)
make run LEVEL=8 QUIET=1 VTK=1         # además escribe output/octree_mixed_adaptive_level_8.vtk
make comparar LEVEL=7 MODE=adaptive    # compara 1 a 1 contra MixedOcTree y mide tiempos
make ref                               # solo compila MixedOcTree original en build/ref/
./medir.sh 5                           # tiempos: MixedOcTree, experimental4 y base
python3 memoria.py                     # pico de memoria de los tres
./figuras/generar.sh                   # regenera las figuras de img/ (exp4 y base)

./octree_mixed <nivel> [<modelo.mdl>] [opciones]
./comparar.sh [nivel] [adaptive|uniform] [modelo.mdl]
```

| Opción | Makefile | Efecto |
|---|---|---|
| `-a`, `--adaptive` | `MODE=adaptive` | refina los cubos que cortan la superficie, con balance 2:1 (por defecto). Equivale a `mesher_roi -s N` |
| `-u`, `--uniform` | `MODE=uniform` | refina todos los cubos. Equivale a `mesher_roi -a N` |
| `-q`, `--quiet` | `QUIET=1` | sin detalle por nivel |
| `--vtk archivo` | `VTK=1` | VTK Legacy binario con `state` (1 dentro, 2 borde) y `level` |
| `--oct archivo` | — | `.oct` con el formato de MixedOcTree (lo usa `comparar.sh`) |
| `<modelo.mdl>` | `MDL=...` | malla de entrada (por defecto `../cortex.mdl`) |

El nivel máximo es 16. `make clean` borra `build/`, el binario y `output/`.

### Qué hace `comparar.sh`

1. Compila `octree_mixed`, `compare_oct` y MixedOcTree original
   (`build/ref/mesher_roi`, con `-O3`; su CMake no activa optimización). El
   submódulo no se modifica.
2. Ejecuta los dos con la misma malla y el mismo nivel. La referencia escribe en
   `output/ref/`, la GPU en `output/`.
3. `compare_oct` compara los dos `.oct` hoja por hoja. Termina con
   `RESULTADO: mallas IDÉNTICAS` (salida 0) o `DIFIEREN` (salida 2).
4. Muestra el tiempo de mallado de ambos y la aceleración.

**Tiempo que se compara**: grilla inicial + refinamiento con balance 2:1.
- MixedOcTree: `generateGridMesh` + `Refine Octant` de su propio log. Quedan fuera
  la lectura de la malla, los templates de transición, la malla mixta y la escritura.
- GPU: lo mismo, medido con la GPU sincronizada. Quedan fuera la lectura y el
  preproceso de la malla, la subida a VRAM, la creación del contexto CUDA y la
  copia del resultado al host.

**Memoria**: MixedOcTree guarda puntos y un mapa de aristas en RAM. En una
máquina con 7 GB, `-a 8` (uniforme nivel 8) muere por falta de memoria durante el
nivel 7, así que esa comparación no se puede hacer. La versión GPU lo resuelve
con 444 MB de VRAM.

---

## Resultados con cortex.mdl

RTX 4050 Laptop 6 GB; MixedOcTree en 1 hilo de CPU. **Tiempos: mediana de 5
corridas** (`./medir.sh`). MixedOcTree y experimental4 generan la misma malla
(idéntica hoja por hoja en las 55 corridas). La versión base (`../src`) genera
**otra malla**: parte de un solo cubo raíz, con celdas más gruesas al mismo nivel.

| Modo | Nivel | Hojas Mixed / exp4 | MixedOcTree | experimental4 | Hojas base | Base |
|---|---:|---:|---:|---:|---:|---:|
| adaptativo | 3 | 484 | 24 ms | 47,1 ms | 252 | 10 ms |
| adaptativo | 4 | 2.241 | 55 ms | 51,7 ms | 1.173 | 13 ms |
| adaptativo | 5 | 10.123 | 149 ms | 56,6 ms | 5.501 | 17 ms |
| adaptativo | 6 | 43.904 | 563 ms | 66,6 ms | 24.917 | 27 ms |
| adaptativo | 7 | 183.473 | 2.262 ms | 86,6 ms | 105.634 | 58 ms |
| adaptativo | 8 | 751.949 | 9.139 ms | 144,5 ms | 435.534 | 176 ms |
| uniforme | 3 | 526 | 26 ms | 39,7 ms | 259 | 8 ms |
| uniforme | 4 | 3.347 | 59 ms | 52,3 ms | 1.572 | 11 ms |
| uniforme | 5 | 23.605 | 192 ms | 57,1 ms | 10.646 | 15 ms |
| uniforme | 6 | 176.071 | 864 ms | 71,1 ms | 78.019 | 35 ms |
| uniforme | 7 | 1.357.611 | 5.319 ms | 94,1 ms | 596.068 | 161 ms |

### Memoria (pico)

| Modo | Nivel | MixedOcTree (RAM) | experimental4 (VRAM) | Base (VRAM) |
|---|---:|---:|---:|---:|
| adaptativo | 3 | 8,8 MB | 0,9 MB | 0,15 MB |
| adaptativo | 4 | 12,5 MB | 1,0 MB | 0,26 MB |
| adaptativo | 5 | 30,1 MB | 1,4 MB | 0,79 MB |
| adaptativo | 6 | 104 MB | 3,2 MB | 3,0 MB |
| adaptativo | 7 | 407 MB | 10,2 MB | 12,4 MB |
| adaptativo | 8 | 1.637 MB | 38,3 MB | 50,5 MB |
| uniforme | 3 | 8,8 MB | 0,9 MB | 0,15 MB |
| uniforme | 4 | 12,4 MB | 1,1 MB | 0,30 MB |
| uniforme | 5 | 41,3 MB | 2,0 MB | 1,3 MB |
| uniforme | 6 | 243 MB | 8,6 MB | 7,9 MB |
| uniforme | 7 | 1.748 MB | 58,3 MB | 57,3 MB |

Cómo se mide (`python3 memoria.py`):
- MixedOcTree: RAM residente máxima del proceso al terminar el octree, antes de la
  malla mixta (incluye el ejecutable y la malla).
- experimental4: pico de VRAM de sus buffers propios (malla en `double`, hojas,
  listas de triángulos y auxiliares).
- Base: su "pico calculado del algoritmo".
- Las cifras de GPU **no** incluyen los temporales internos de Thrust ni el contexto
  CUDA (cerca de 1 GB). RAM y VRAM no son el mismo recurso.

### Niveles altos, solo GPU (una corrida)

| Modo | Nivel | exp4: hojas | exp4: tiempo | exp4: VRAM | Base: hojas | Base: tiempo | Base: VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| adaptativo | 9 | 3.047.636 | 216 ms | 151 MB | 1.774.809 | 461 ms | 204 MB |
| adaptativo | 10 | 12.258.405 | 634 ms | 600 MB | 7.161.958 | 1.824 ms | 822 MB |
| uniforme | 8 | 10.661.100 | 208 ms | 444 MB | 4.653.818 | 843 ms | 437 MB |

MixedOcTree uniforme nivel 8 muere por falta de memoria en una máquina con 7 GB.

### Lectura

- Contra MixedOcTree (mismo trabajo): la GPU tiene un costo fijo de unos 45 ms, así
  que pierde en nivel 3, empata en el 4 y llega a **63×** (adaptativo 8) y **57×**
  (uniforme 7).
- Contra la base (malla distinta): la base es más rápida en niveles bajos y medios.
  experimental4 la supera desde el nivel 8 adaptativo y el 7 uniforme, generando
  entre 1,7 y 2,3 veces más hojas.
- La comparación con MixedOcTree es GPU contra **un hilo** de CPU, no contra CPU
  paralela. Los tiempos excluyen la lectura de la malla, la creación del contexto
  CUDA, la subida a VRAM y la escritura de archivos.

Además de `cortex.mdl`, las 19 mallas `.mdl` de `external/MixedOcTree/data/`
(contando cortex) dan resultado idéntico en nivel 5, en ambos modos.

Datos de cada corrida: `resultados/tiempos_cortex.csv` y
`resultados/memoria_cortex.csv`.

---

## Figuras (cortex.mdl)

Un color por nivel de octante: 1 morado, 2 azul oscuro, 3 azul, 4 turquesa,
5 verde, 6 amarillo, 7 rojo. La línea negra es el modelo original.
Se regeneran con `./figuras/generar.sh` (requiere python3 con numpy, matplotlib y
pillow).

Refinamiento en 3D (adaptativo, mitad superior cortada):

![Refinamiento 3D](img/cortex_3d.gif)

Los siete niveles, en un corte:

![Niveles 1 a 7](img/cortex_capas.png)

![Animación 2D](img/cortex_capas.gif)

Contra el modelo original, con acercamiento:

![Octree contra modelo](img/cortex_vs_modelo.png)

Otras: [`cortex_corte.png`](img/cortex_corte.png),
[`cortex_3d_nivel7.png`](img/cortex_3d_nivel7.png).

### Comparación visual con la versión base

Las mismas figuras, generadas con la versión base (`../octree`, un solo cubo
raíz), con la misma paleta y el mismo encuadre. **Ojo:** el mismo color es el
mismo número de nivel, no el mismo tamaño de celda. La raíz de la base mide 186,8
y las de experimental4 134,7, así que en el nivel 7 las celdas miden 1,46 y 1,05.

Nivel 7 en 3D (izquierda base, derecha experimental4):

![Comparación 3D](img/comparacion_3d_nivel7.png)

Los siete niveles en un corte (arriba base, abajo experimental4):

![Comparación por niveles](img/comparacion_capas.png)

Adaptativo nivel 7 contra el modelo original:

![Comparación contra el modelo](img/comparacion_vs_modelo.png)

Figuras de la base por separado (prefijo `base_`):
[`base_cortex_3d.gif`](img/base_cortex_3d.gif),
[`base_cortex_capas.gif`](img/base_cortex_capas.gif),
[`base_cortex_capas.png`](img/base_cortex_capas.png),
[`base_cortex_corte.png`](img/base_cortex_corte.png),
[`base_cortex_vs_modelo.png`](img/base_cortex_vs_modelo.png),
[`base_cortex_3d_nivel7.png`](img/base_cortex_3d_nivel7.png).

---

## Qué reproduce de MixedOcTree

| Paso | MixedOcTree | Aquí |
|---|---|---|
| Grilla inicial | `GridMesher::generatePoints`: cubos de lado `1,01 × lado menor`, centrados en la malla | igual (`buildGrid`, host) |
| Raíces | se descartan las que no cortan ningún triángulo | igual (kernel por par raíz-triángulo) |
| Qué se refina | `-s`: octantes con triángulos; `-a`: todos | igual |
| Triángulos de cada hijo | solo se prueban los del padre (`IntersectionsVisitor`) | igual, un hilo por par padre-triángulo |
| Hijo sin triángulos | se conserva si `isItIn` lo da por dentro; los hijos de un padre sin triángulos se conservan siempre | igual |
| Balance 2:1 | vía mapa de aristas: vecinos por cara y por arista | igual, por cara y arista (no vértice), con búsqueda binaria sobre claves ordenadas |
| Aritmética | `double` | `double`, mismas fórmulas y mismo orden de operaciones |

Detalles necesarios para obtener exactamente el mismo resultado:
- Las coordenadas de cada celda se calculan por bisección desde la raíz con
  `(max - min) / 2 + min`, la misma cuenta que hace `SplitVisitor`. Calcular
  `min + i × lado` da otros redondeos y cambia decisiones en casos tangentes.
- Se compila con `--fmad=false` para que nvcc no fusione multiplicaciones y sumas
  (FMA), cosa que la referencia en CPU no hace.
- La pseudo-normal de una arista de borde usa la cara 0 como "otra cara", igual
  que `SurfEdge::getOtherFace`.

## Diferencias con el proyecto base (`src/`)

- Grilla de raíces en vez de un cubo. El nivel N de aquí tiene celdas más finas
  que el nivel N del base (en cortex, 4,21 contra 5,56 en el nivel 5), así que
  **los conteos no son comparables con los del base**; esta variante se compara
  con MixedOcTree.
- La clasificación no es SAT + rayo contra todos los triángulos: se heredan los
  triángulos del padre y dentro/fuera usa la distancia con signo de MixedOcTree.
- Hoja `Leaf` de 24 B (coordenadas enteras, nivel y rango en un arreglo de
  triángulos). La geometría se reconstruye desde la grilla.
- Balance 2:1 por cara y arista, no por vértice.
- No participa en `../verificar.sh`.

## Archivos

| Archivo | Contenido |
|---|---|
| `src/geom.cuh` | geometría `__host__ __device__` portada de MixedOcTree (intersección triángulo-caja, distancia con signo, `isItIn`) |
| `src/octree_mixed.cu` | grilla inicial, marcado, balance 2:1 y subdivisión en GPU |
| `src/host.cpp` | lectura del `.mdl`, pseudo-normales, grilla inicial y escritura de `.oct` y VTK |
| `src/main.cu` | línea de comandos y resumen |
| `tests/compare_oct.cpp` | comparador de `.oct` hoja por hoja |
| `comparar.sh` | ejecuta ambos, compara y mide tiempos |
| `medir.sh` | repite las mediciones de tiempo, incluida la versión base |
| `memoria.py` | pico de memoria de los tres programas |
| `resultados/` | CSV con las mediciones |
| `figuras/`, `img/` | scripts y figuras generadas |

## Licencia

`src/geom.cuh` y partes de `src/host.cpp` son traducciones de código de
Mix-mesher (Copyright (C) 2013-2017 Claudio Lobos), distribuido bajo GNU GPL v3 o
posterior. Ese código conserva su licencia.
