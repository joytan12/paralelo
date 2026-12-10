#!/bin/bash
# Campaña de cuatro superficies con el código corregido, mismo protocolo que la
# del 15 de noviembre: profundidad 10, plazo 3600 s (1800 s OpenMP adaptativo).
# Tras cada par de corridas se compara hoja por hoja y se verifica el 2:1.
B=${B:-$HOME/verif}
R=/home/joytan/paralelo
D=$R/external/MixedOcTree/data
OUT=$B/campana
mkdir -p "$OUT" "$B/run/output"
V=$B/verificar_vtk

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$OUT/master.log"; }

run() { # nombre plazo binario nivel malla modo
    log "INICIO $1 (timeout $2 s)"
    (cd "$B/run" && /usr/bin/time -v -o "$OUT/$1.time" timeout "$2" stdbuf -oL -eL "$3" "$4" "$5" "--$6" >"$OUT/$1.log" 2>&1)
    local rc=$?
    echo $rc >"$OUT/$1.exit"
    log "FIN $1 exit=$rc"
}

check() { # modelo modo nivel
    local m=$D/$1.mdl g c
    if [ "$2" = adaptive ]; then
        g=$B/run/output/octree_pruned_level_$3.vtk
        c=$B/run/output/octree_cpu_multi_level_$3.vtk
    else
        g=$B/run/output/octree_uniform_level_$3.vtk
        c=$B/run/output/octree_cpu_multi_uniform_level_$3.vtk
    fi
    if [ -f "$g" ] && [ -f "$c" ] && grep -q 'completado exitosamente' "$OUT/$1_cpu_$2.log" 2>/dev/null || [ -n "$4" ]; then
        log "COMPARAR $1 $2 $3: $($V comparar "$m" "$g" "$c" 2>&1)"
    fi
    if [ "$2" = adaptive ] && [ -f "$g" ]; then
        log "BALANCE gpu $1 $3: $($V balance "$m" "$g" 2>&1)"
    fi
    rm -f "$g" "$c"
}

log "CAMPANA INICIO"
for m in cortex sein femur sutureHC; do
    mdl=$D/$m.mdl
    run ${m}_gpu_adaptive 3600 $B/octree 10 $mdl adaptive
    run ${m}_gpu_uniform 3600 $B/octree 10 $mdl uniform
    run ${m}_cpu_uniform 3600 $B/cpu_multi/octree_cpu_mt 10 $mdl uniform
    check $m uniform 10
    run ${m}_cpu_adaptive 1800 $B/cpu_multi/octree_cpu_mt 10 $mdl adaptive
    check $m adaptive 10
done

# Igualdad hoja por hoja en el mayor nivel común donde el 10 no se completó.
log "COMPARACIONES EN EL MAYOR NIVEL COMUN"
extra() { # modelo modo nivel
    local mdl=$D/$1.mdl
    (cd "$B/run" && "$B/octree" $3 "$mdl" "--$2" --quiet >/dev/null 2>&1)
    (cd "$B/run" && "$B/cpu_multi/octree_cpu_mt" $3 "$mdl" "--$2" >/dev/null 2>&1)
    check $1 $2 $3 forzar
}
for m in cortex sein femur sutureHC; do
    grep -q 'completado exitosamente' "$OUT/${m}_cpu_uniform.log" || extra $m uniform 9
done
grep -q 'completado exitosamente' "$OUT/sein_cpu_adaptive.log" || extra sein adaptive 9
grep -q 'completado exitosamente' "$OUT/cortex_cpu_adaptive.log" || extra cortex adaptive 9
log "CAMPANA FIN"
