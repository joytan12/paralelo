#!/bin/bash
# sein uniforme, nivel 9: tiempos de CUDA y OpenMP y comparación hoja por hoja.
B=${B:-$HOME/verif}
D=${D:-$HOME/paralelo/external/MixedOcTree/data}
OUT=$B/campana
mkdir -p "$B/run/output"
cd "$B/run" || exit 1
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$OUT/master.log"; }
run() { # nombre binario
    log "INICIO $1 (nivel 9)"
    /usr/bin/time -v -o "$OUT/$1.time" timeout 3600 stdbuf -oL -eL "$2" 9 "$D/sein.mdl" --uniform >"$OUT/$1.log" 2>&1
    local rc=$?
    echo $rc >"$OUT/$1.exit"
    log "FIN $1 exit=$rc"
}
run sein_gpu_uniform_r2 "$B/octree"
run sein_cpu_uniform "$B/cpu_multi/octree_cpu_mt"
g=output/octree_uniform_level_9.vtk
c=output/octree_cpu_multi_uniform_level_9.vtk
log "COMPARAR sein uniform 9: $("$B/verificar_vtk" comparar "$D/sein.mdl" $g $c 2>&1)"
rm -f $g $c
