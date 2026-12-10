#!/bin/bash
# Verificación 2:1 e igualdad hoja por hoja en cortex.
B=${B:-$HOME/verif}
MDL=${MDL:-$HOME/paralelo/cortex.mdl}
cd "$B" || exit 1
mkdir -p run/output run/old/output
V=$B/verificar_vtk

echo "== CONTROL: cpu_multi a38c1f3 (tolerancia 1e-5), adaptativo 7"
(cd run/old && "$B/old/cpu_multi/octree_cpu_mt" 7 "$MDL" --adaptive >/dev/null)
$V balance "$MDL" run/old/output/octree_cpu_multi_level_7.vtk; echo "exit=$?"

for n in 5 7 8; do
    echo "== cortex adaptativo $n"
    (cd run && "$B/octree" $n "$MDL" --adaptive --quiet >/dev/null) || echo FALLA-GPU
    (cd run && "$B/cpu_multi/octree_cpu_mt" $n "$MDL" --adaptive >/dev/null) || echo FALLA-CPU
    g=run/output/octree_pruned_level_$n.vtk
    c=run/output/octree_cpu_multi_level_$n.vtk
    $V balance "$MDL" $g; echo "gpu exit=$?"
    $V balance "$MDL" $c; echo "cpu exit=$?"
    $V comparar "$MDL" $g $c; echo "cmp exit=$?"
    if [ $n -le 7 ]; then ./vtk_refinement_analyzer/vtk_refinement_analyzer $g | tail -2; fi
    rm -f $g $c
done

for n in 9 10 11; do
    echo "== cortex adaptativo $n (CUDA)"
    (cd run && "$B/octree" $n "$MDL" --adaptive --quiet >/dev/null) || echo FALLA-GPU
    g=run/output/octree_pruned_level_$n.vtk
    $V balance "$MDL" $g; echo "gpu exit=$?"
    [ $n = 9 ] && mv $g run/gpu_cortex_adaptive_9.vtk
    rm -f $g
done
rm -rf run/old
echo FIN
