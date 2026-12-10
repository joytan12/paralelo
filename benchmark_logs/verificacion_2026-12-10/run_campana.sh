#!/bin/bash
# Campaña de cuatro superficies con el código corregido, protocolo del 15 de
# noviembre (profundidad 10; 3600 s, 1800 s en OpenMP adaptativo). Primero las
# corridas de poca memoria (adaptativo) y al final las de modo uniforme.
B=${B:-$HOME/verif}
D=${D:-$HOME/paralelo/external/MixedOcTree/data}
OUT=$B/campana
mkdir -p "$OUT" "$B/run/output"
V=$B/verificar_vtk
GPU=$B/octree
CPU=$B/cpu_multi/octree_cpu_mt

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$OUT/master.log"; }
ok() { grep -q 'completado exitosamente' "$OUT/$1.log" 2>/dev/null; }

run() { # nombre plazo binario nivel malla modo
    log "INICIO $1 (timeout $2 s)"
    (cd "$B/run" && /usr/bin/time -v -o "$OUT/$1.time" timeout "$2" stdbuf -oL -eL "$3" "$4" "$5" "--$6" >"$OUT/$1.log" 2>&1)
    local rc=$?
    echo $rc >"$OUT/$1.exit"
    log "FIN $1 exit=$rc"
}

vtk() { # impl modo nivel
    local base=$B/run/output/octree
    case $1-$2 in
        gpu-adaptive) echo ${base}_pruned_level_$3.vtk ;;
        gpu-uniform) echo ${base}_uniform_level_$3.vtk ;;
        cpu-adaptive) echo ${base}_cpu_multi_level_$3.vtk ;;
        cpu-uniform) echo ${base}_cpu_multi_uniform_level_$3.vtk ;;
    esac
}

check() { # modelo modo nivel: compara hoja por hoja y verifica 2:1
    local mdl=$D/$1.mdl g c
    g=$(vtk gpu $2 $3)
    c=$(vtk cpu $2 $3)
    [ -f "$g" ] && [ -f "$c" ] && log "COMPARAR $1 $2 $3: $($V comparar "$mdl" "$g" "$c" 2>&1)"
    [ $2 = adaptive ] && [ -f "$g" ] && log "BALANCE gpu $1 $3: $($V balance "$mdl" "$g" 2>&1)"
    rm -f "$g" "$c"
}

extra() { # modelo modo nivel: mayor nivel común cuando el 10 no se completó
    local mdl=$D/$1.mdl
    log "EXTRA $1 $2 $3"
    (cd "$B/run" && "$GPU" $3 "$mdl" "--$2" --quiet >/dev/null 2>&1)
    (cd "$B/run" && "$CPU" $3 "$mdl" "--$2" >/dev/null 2>&1)
    check $1 $2 $3
}

log "CAMPANA 2 INICIO"
# --- Modo adaptativo -------------------------------------------------------
for m in sutureHC femur sein cortex; do
    [ $m = cortex ] || run ${m}_gpu_adaptive 3600 $GPU 10 $D/$m.mdl adaptive
    run ${m}_cpu_adaptive 1800 $CPU 10 $D/$m.mdl adaptive
    if ok ${m}_cpu_adaptive; then
        check $m adaptive 10
    else
        [ -f "$(vtk gpu adaptive 10)" ] && log "BALANCE gpu $m 10: $($V balance $D/$m.mdl $(vtk gpu adaptive 10) 2>&1)"
        rm -f "$(vtk gpu adaptive 10)" "$B"/run/output/*.vtk
        extra $m adaptive 9
    fi
done
log "ADAPTATIVO COMPLETO"

# --- Modo uniforme ---------------------------------------------------------
for m in sutureHC femur cortex sein; do
    [ $m = cortex ] || run ${m}_gpu_uniform 3600 $GPU 10 $D/$m.mdl uniform
    run ${m}_cpu_uniform 3600 $CPU 10 $D/$m.mdl uniform
    if ok ${m}_cpu_uniform; then
        check $m uniform 10
    else
        rm -f "$B"/run/output/*.vtk
        extra $m uniform 9
    fi
done
log "CAMPANA 2 FIN"
