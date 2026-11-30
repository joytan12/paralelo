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

## Resultados (cortex.mdl, RTX 4050 Laptop 6 GB contra MixedOcTree en 1 hilo de CPU)

Todas las filas son **idénticas hoja por hoja**.

| Modo | Nivel | Hojas | MixedOcTree | GPU | Aceleración |
|---|---:|---:|---:|---:|---:|
| adaptativo | 1 | 24 | 5 ms | 28,9 ms | 0,2× |
| adaptativo | 3 | 484 | 27 ms | 47,5 ms | 0,6× |
| adaptativo | 5 | 10.123 | 156 ms | 59,6 ms | 2,6× |
| adaptativo | 6 | 43.904 | 551 ms | 68,1 ms | 8,1× |
| adaptativo | 7 | 183.473 | 2.245 ms | 90,7 ms | 24,8× |
| adaptativo | 8 | 751.949 | 9.986 ms | 142,9 ms | 70× |
| uniforme | 1 | 24 | 6 ms | 27,8 ms | 0,2× |
| uniforme | 3 | 526 | 26 ms | 47,5 ms | 0,5× |
| uniforme | 5 | 23.605 | 190 ms | 56,7 ms | 3,4× |
| uniforme | 6 | 176.071 | 917 ms | 72,1 ms | 12,7× |
| uniforme | 7 | 1.357.611 | 5.549 ms | 117,2 ms | 47× |

Solo GPU (sin referencia posible o demasiado lenta):

| Modo | Nivel | Hojas | GPU | Pico VRAM |
|---|---:|---:|---:|---:|
| uniforme | 8 | 10.661.100 | 182,5 ms | 444 MB |
| adaptativo | 9 | 3.047.636 | 264,8 ms | 151 MB |
| adaptativo | 10 | 12.258.405 | 565,3 ms | 600 MB |

Además de `cortex.mdl`, las 19 mallas `.mdl` de `external/MixedOcTree/data/`
(contando cortex) dan resultado idéntico en nivel 5, en ambos modos.

En niveles bajos la GPU es más lenta: hay un costo fijo de unos 30 ms (lanzamientos
de kernels y temporales de Thrust) y muy poco trabajo que repartir. El cruce está
cerca del nivel 4. Los tiempos son de una sola corrida.

El pico de VRAM cuenta los buffers propios (malla en doble precisión, hojas, listas
de triángulos y auxiliares), sin los temporales internos de Thrust ni el contexto CUDA.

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

## Licencia

`src/geom.cuh` y partes de `src/host.cpp` son traducciones de código de
Mix-mesher (Copyright (C) 2013-2017 Claudio Lobos), distribuido bajo GNU GPL v3 o
posterior. Ese código conserva su licencia.
