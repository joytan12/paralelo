#!/bin/bash
# Casos controlados: cada salida se contrasta con la geometrÃ­a exacta.
B=${B:-$HOME/trabajo_comp}
C=$B/casos
V=$B/verificar_vtk
OUT=$B/casos_controlados.log
: > $OUT
cd $B/run || exit 1
mkdir -p output
log() { echo "$*" | tee -a $OUT; }
for caso in cubo icosfera1 cascara; do
    extra=""; [ $caso = cascara ] && extra=12
    for modo in adaptive uniform; do
        L=8; [ $modo = uniform ] && L=7
        if [ $modo = adaptive ]; then g=output/octree_pruned_level_$L.vtk; c=output/octree_cpu_multi_level_$L.vtk
        else g=output/octree_uniform_level_$L.vtk; c=output/octree_cpu_multi_uniform_level_$L.vtk; fi
        $B/octree $L $C/$caso.mdl --$modo --quiet >/dev/null || log "FALLA GPU $caso $modo"
        $B/cpu_multi/octree_cpu_mt $L $C/$caso.mdl --$modo --quiet >/dev/null || log "FALLA CPU $caso $modo"
        log "== $caso $modo nivel $L"
        log "GPU: $($V geometria $C/$caso.mdl $g $extra | tr '\n' ' ')"
        log "CPU: $($V geometria $C/$caso.mdl $c $extra | tr '\n' ' ')"
        log "GPU frente a CPU: $($V comparar $C/$caso.mdl $g $c)"
        log "Balance GPU: $($V balance $C/$caso.mdl $g)"
        rm -f $g $c
    done
done
# Control negativo: una salida alterada a propósito debe ser rechazada.
$B/cpu_multi/octree_cpu_mt 6 $C/cubo.mdl --adaptive --quiet >/dev/null
python3 $(dirname "$0")/control_negativo.py output/octree_cpu_multi_level_6.vtk alterado.vtk >/dev/null
log "== control negativo (cubo adaptativo 6, 100 estados cambiados y 200 hojas eliminadas)"
log "original: $($V geometria $C/cubo.mdl output/octree_cpu_multi_level_6.vtk | tail -1)"
log "alterado: $($V geometria $C/cubo.mdl alterado.vtk | tail -1)"
rm -f alterado.vtk output/octree_cpu_multi_level_6.vtk
