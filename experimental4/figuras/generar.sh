#!/usr/bin/env bash
# Regenera las figuras de img/ a partir de cortex.mdl, para experimental4 y
# para la versión base (../octree), más las figuras que comparan ambas.
# Requiere python3 con numpy, matplotlib y pillow. Tarda unos minutos.
set -euo pipefail
cd "$(dirname "$0")/.."
AQUI=$(pwd)
make -s
make -s -C ..
mkdir -p output/capas output/base/capas img

# experimental4
for L in 1 2 3 4 5 6 7; do
    ./octree_mixed "$L" ../cortex.mdl -q --vtk "output/capas/cortex_$L.vtk" > /dev/null
done
./octree_mixed 5 ../cortex.mdl -q --vtk output/cortex_adaptive_5.vtk > /dev/null
./octree_mixed 7 ../cortex.mdl -q --vtk output/cortex_adaptive_7.vtk > /dev/null
./octree_mixed 6 ../cortex.mdl -u -q --vtk output/cortex_uniform_6.vtk > /dev/null

# Versión base: escribe en ./output/octree_{pruned|uniform}_level_N.vtk, así que
# se ejecuta en una carpeta temporal para no pisar las salidas del proyecto.
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/output"
base() {   # base <nivel> <adaptive|uniform> <destino>
    local tipo=pruned
    [ "$2" = uniform ] && tipo=uniform
    (cd "$TMP" && "$AQUI/../octree" "$1" "$AQUI/../cortex.mdl" "--$2" --quiet > /dev/null)
    mv "$TMP/output/octree_${tipo}_level_$1.vtk" "$3"
}
for L in 1 2 3 4 5 6 7; do
    base "$L" adaptive "output/base/capas/cortex_$L.vtk"
done
base 5 adaptive output/base/cortex_adaptive_5.vtk
base 7 adaptive output/base/cortex_adaptive_7.vtk
base 6 uniform output/base/cortex_uniform_6.vtk

python3 figuras/figuras2d.py
python3 figuras/figura3d.py
echo "Figuras en $(pwd)/img"
