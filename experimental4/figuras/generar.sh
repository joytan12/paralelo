#!/usr/bin/env bash
# Regenera las figuras de img/ a partir de cortex.mdl.
# Requiere python3 con numpy, matplotlib y pillow. Tarda unos minutos.
set -euo pipefail
cd "$(dirname "$0")/.."
make -s
mkdir -p output/capas img
for L in 1 2 3 4 5 6 7; do
    ./octree_mixed "$L" ../cortex.mdl -q --vtk "output/capas/cortex_$L.vtk" > /dev/null
done
./octree_mixed 5 ../cortex.mdl -q --vtk output/cortex_adaptive_5.vtk > /dev/null
./octree_mixed 7 ../cortex.mdl -q --vtk output/cortex_adaptive_7.vtk > /dev/null
./octree_mixed 6 ../cortex.mdl -u -q --vtk output/cortex_uniform_6.vtk > /dev/null
python3 figuras/figuras2d.py
python3 figuras/figura3d.py
echo "Figuras en $(pwd)/img"
