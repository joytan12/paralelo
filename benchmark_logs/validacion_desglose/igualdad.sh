B=${B:-$HOME/trabajo_comp}
V=$B/verificar_vtk
D=${D:-$HOME/paralelo/external/MixedOcTree/data}
OUT=$B/igualdad.log
: > $OUT
cd $B/run || exit 1
mkdir -p single/output
for m in cortex sutureHC femur sein; do
  for modo in adaptive uniform; do
    L=7
    if [ $modo = adaptive ]; then g=output/octree_pruned_level_$L.vtk; c=output/octree_cpu_multi_level_$L.vtk
    else g=output/octree_uniform_level_$L.vtk; c=output/octree_cpu_multi_uniform_level_$L.vtk; fi
    $B/octree $L $D/$m.mdl --$modo --quiet >/dev/null && mv $g base.vtk
    $B/octree $L $D/$m.mdl --$modo --quiet --heredar >/dev/null && mv $g gh.vtk
    $B/cpu_multi/octree_cpu_mt $L $D/$m.mdl --$modo --quiet >/dev/null && mv $c c0.vtk
    $B/cpu_multi/octree_cpu_mt $L $D/$m.mdl --$modo --quiet --heredar >/dev/null && mv $c ch.vtk
    for x in gh c0 ch; do echo "$m $modo $L base_gpu vs $x: $($V comparar $D/$m.mdl base.vtk $x.vtk)" >> $OUT; done
    rm -f base.vtk gh.vtk c0.vtk ch.vtk
  done
done
for modo in adaptive uniform; do
  for h in "" --heredar; do
    (cd single && $B/cpu_single/octree_cpu 6 $D/cortex.mdl --$modo --quiet $h | grep 'Dentro:' | tail -1 | sed "s/^/cpu_single cortex $modo 6 $h: /") >> $OUT
  done
done
cat $OUT
