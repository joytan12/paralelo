#!/usr/bin/env bash
# Ejecuta MixedOcTree (referencia) y octree_mixed con la misma entrada,
# compara las hojas 1 a 1 y muestra los tiempos de mallado.
#
# Uso: ./comparar.sh [nivel] [adaptive|uniform] [modelo.mdl]
# Salida: 0 si las mallas son idénticas.
set -euo pipefail

NIVEL=${1:-5}
MODO=${2:-adaptive}
MDL=$(realpath "${3:-$(dirname "$0")/../cortex.mdl}")
cd "$(dirname "$0")"

case "$MODO" in
    adaptive) REF_FLAG=-s; OUR_FLAG=--adaptive ;;
    uniform)  REF_FLAG=-a; OUR_FLAG=--uniform ;;
    *) echo "MODO inválido: $MODO (adaptive o uniform)" >&2; exit 1 ;;
esac

make -s all ref
mkdir -p output/ref
NOMBRE="${MODO}_${NIVEL}"
REF_OCT="output/ref/$NOMBRE.oct"
OUR_OCT="output/$NOMBRE.oct"
REF_LOG="output/ref/$NOMBRE.log"
OUR_LOG="output/$NOMBRE.log"
rm -f "$REF_OCT" "$OUR_OCT"

echo "== MixedOcTree (CPU, 1 hilo): mesher_roi $REF_FLAG $NIVEL"
(cd output/ref && ../../build/ref/mesher_roi -d "$MDL" "$REF_FLAG" "$NIVEL" -u "$NOMBRE") > "$REF_LOG" 2>&1 \
    || echo "   (mesher_roi terminó con error después del octree; ver $REF_LOG)"
[ -s "$REF_OCT" ] || { echo "La referencia no generó $REF_OCT; ver $REF_LOG" >&2; exit 1; }

echo "== octree_mixed (GPU): $NIVEL $OUR_FLAG"
./octree_mixed "$NIVEL" "$MDL" "$OUR_FLAG" --quiet --oct "$OUR_OCT" > "$OUR_LOG"

echo
echo "== Comparación hoja por hoja"
ESTADO=0
./build/compare_oct "$REF_OCT" "$OUR_OCT" || ESTADO=$?

# Referencia: solo grilla inicial + refinamiento con balance (se excluyen las
# plantillas de transición, la escritura y las etapas de malla mixta).
ms() { sed -n "s/.*$1.* in \([0-9]*\) ms.*/\1/p" "$REF_LOG" | head -1; }
REF_GRID=$(ms "generateGridMesh")
REF_REF=$(ms "Refine Octant")
OUR_MS=$(sed -n 's/^Tiempo de mallado : \([0-9.]*\) ms.*/\1/p' "$OUR_LOG")

echo
echo "== Tiempo de mallado (grilla inicial + refinamiento)"
echo "  MixedOcTree : $((REF_GRID + REF_REF)) ms (grilla $REF_GRID + refinamiento $REF_REF)"
echo "  octree_mixed: $OUR_MS ms"
awk -v r=$((REF_GRID + REF_REF)) -v o="$OUR_MS" \
    'BEGIN { if (o > 0 && r > 0) printf "  Aceleración : %.1fx\n", r / o }'

exit $ESTADO
