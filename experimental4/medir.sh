#!/usr/bin/env bash
# Mide el tiempo de mallado de tres programas sobre la misma malla:
#   MixedOcTree (CPU, 1 hilo), experimental4 (GPU) y la versión base (GPU).
# MixedOcTree y experimental4 generan la misma malla (se verifica en cada
# corrida); la versión base genera otra (un solo cubo raíz).
#
# Uso: ./medir.sh [repeticiones] [modelo.mdl]
# Deja cada corrida en resultados/tiempos_<modelo>.csv y muestra las medianas.
set -euo pipefail

REPS=${1:-5}
MDL=$(realpath "${2:-$(dirname "$0")/../cortex.mdl}")
cd "$(dirname "$0")"
AQUI=$(pwd)

make -s all ref
make -s -C ..
mkdir -p resultados
CSV="$AQUI/resultados/tiempos_$(basename "$MDL" .mdl).csv"
echo "modo,nivel,rep,hojas,mixedoctree_ms,experimental4_ms,identicas,hojas_base,base_ms" > "$CSV"

# La versión base escribe su VTK en ./output: se ejecuta en una carpeta
# temporal para no pisar los archivos del proyecto.
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/output"

for modo in adaptive uniform; do
    niveles="3 4 5 6 7 8"
    # MixedOcTree uniforme nivel 8 necesita más de 7 GB de RAM.
    [ "$modo" = uniform ] && niveles="3 4 5 6 7"
    for L in $niveles; do
        for rep in $(seq "$REPS"); do
            identicas=si
            out=$(./comparar.sh "$L" "$modo" "$MDL" 2>&1) || identicas=no
            ref=$(echo "$out" | sed -n 's/.*MixedOcTree : \([0-9]*\) ms.*/\1/p')
            gpu=$(echo "$out" | sed -n 's/.*octree_mixed: \([0-9.]*\) ms.*/\1/p')
            hojas=$(echo "$out" | sed -n 's/.*Hojas idénticas[^:]*: //p')

            base=$(cd "$TMP" && "$AQUI/../octree" "$L" "$MDL" "--$modo" --quiet)
            hojas_base=$(echo "$base" | sed -n 's/.*Resultado final: \([0-9]*\) cubos.*/\1/p')
            base_ms=$(echo "$base" | sed -n 's/.*Tiempo total de refinamiento *: \([0-9.]*\) s.*/\1/p' \
                      | awk '{printf "%.0f", $1 * 1000}')
            rm -f "$TMP"/output/*.vtk
            echo "$modo,$L,$rep,$hojas,$ref,$gpu,$identicas,$hojas_base,$base_ms" >> "$CSV"
        done
        echo "listo: $modo nivel $L"
    done
done

echo
awk -F, '
function mediana(s,   v, n, i, j, t) {
    n = split(s, v, " ")
    for (i = 2; i <= n; i++) { t = v[i] + 0; for (j = i - 1; j >= 1 && v[j] + 0 > t; j--) v[j+1] = v[j]; v[j+1] = t }
    return n % 2 ? v[(n+1)/2] : (v[n/2] + v[n/2+1]) / 2
}
NR > 1 {
    k = $1 " " $2
    if (!(k in h)) { orden[++nk] = k; h[k] = $4; hb[k] = $8 }
    r[k] = r[k] " " $5; g[k] = g[k] " " $6; b[k] = b[k] " " $9
    total[k]++; if ($7 == "si") ok[k]++
}
END {
    printf "%-12s %10s %13s %14s %10s %10s %s\n", "modo nivel", "hojas", "MixedOcTree", "experimental4", "hojas base", "base", "idénticas"
    for (i = 1; i <= nk; i++) {
        k = orden[i]
        printf "%-12s %10d %10.0f ms %11.1f ms %10d %7.0f ms %d/%d\n", k, h[k], mediana(r[k]), mediana(g[k]), hb[k], mediana(b[k]), ok[k], total[k]
    }
}' "$CSV"
echo "Detalle: $CSV"
