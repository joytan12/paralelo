#!/bin/bash
# Mediciones del desglose por sub-etapa, de la mejora --heredar y del efecto
# del número de triángulos. Uso: mediciones.sh grupo   (ver el case final)
B=${B:-$HOME/trabajo_comp}
D=${D:-$HOME/paralelo}
OUT=$B/mediciones
mkdir -p $OUT $B/run/output
cd $B/run || exit 1

corre() { # nombre impl nivel malla modo [--heredar]
    local nombre=$1 impl=$2 nivel=$3 malla=$4 modo=$5 h=$6 bin
    [ $impl = gpu ] && bin=$B/octree || bin=$B/cpu_multi/octree_cpu_mt
    /usr/bin/time -v -o $OUT/$nombre.time timeout 3600 stdbuf -oL $bin $nivel $malla --$modo $h > $OUT/$nombre.log 2>&1
    echo $? > $OUT/$nombre.exit
    rm -f output/*.vtk
    echo "[$(date +%H:%M:%S)] $nombre exit=$(cat $OUT/$nombre.exit) $(grep -m1 'Tiempo total de refinamiento' $OUT/$nombre.log)"
}

serie() { # modelo malla impl modo nivel repeticiones
    for r in $(seq 1 $6); do
        corre ${1}_${3}_${4}_L${5}_base_r$r $3 $5 $2 $4
        corre ${1}_${3}_${4}_L${5}_heredar_r$r $3 $5 $2 $4 --heredar
    done
}

case $1 in
    cortex_gpu)
        serie cortex $D/cortex.mdl gpu adaptive 11 3
        serie cortex $D/cortex.mdl gpu uniform 9 3 ;;
    cortex_cpu_adaptativo)
        serie cortex $D/cortex.mdl cpu adaptive 8 1 ;;
    cortex_cpu_uniforme)
        serie cortex $D/cortex.mdl cpu uniform 9 1 ;;
    triangulos)
        shift; for k in ${@:-1 2 3 4 5 6}; do
            m=$B/casos/esfera_s$k.mdl
            serie esfera_s$k $m gpu adaptive 7 3
            serie esfera_s$k $m gpu uniform 6 3
            serie esfera_s$k $m cpu adaptive 7 1
            serie esfera_s$k $m cpu uniform 6 1
        done ;;
    uno) shift; corre "$@" ;;
    *) echo "grupo desconocido: $1"; exit 1 ;;
esac
