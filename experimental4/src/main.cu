#include "common.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>

static void usage(const char* program) {
    printf("Uso: %s [nivel] [modelo.mdl] [opciones]\n\n", program);
    printf("  nivel            Profundidad máxima (1 a 16). Por defecto 5.\n");
    printf("  modelo.mdl       Malla triangular. Por defecto ../cortex.mdl.\n\n");
    printf("  -a, --adaptive   Refina los cubos que cortan la superficie, con balance 2:1\n");
    printf("                   (equivale a 'mesher_roi -s N'). Por defecto.\n");
    printf("  -u, --uniform    Refina todos los cubos (equivale a 'mesher_roi -a N').\n");
    printf("  -q, --quiet      Sin detalle por nivel.\n");
    printf("  --oct archivo    Guarda las hojas en formato .oct de MixedOcTree.\n");
    printf("  --vtk archivo    Guarda las hojas en VTK binario (state, level).\n");
    printf("  -h, --help       Muestra esta ayuda.\n");
}

int main(int argc, char* argv[]) {
    int level = 5;
    const char* mdl = "../cortex.mdl";
    const char* oct = nullptr;
    const char* vtk = nullptr;
    bool uniform = false, quiet = false;
    int positional = 0;

    for (int i = 1; i < argc; i++) {
        const char* a = argv[i];
        if (!strcmp(a, "-a") || !strcmp(a, "--adaptive")) uniform = false;
        else if (!strcmp(a, "-u") || !strcmp(a, "--uniform")) uniform = true;
        else if (!strcmp(a, "-q") || !strcmp(a, "--quiet")) quiet = true;
        else if (!strcmp(a, "--oct") && i + 1 < argc) oct = argv[++i];
        else if (!strcmp(a, "--vtk") && i + 1 < argc) vtk = argv[++i];
        else if (!strcmp(a, "-h") || !strcmp(a, "--help")) { usage(argv[0]); return 0; }
        else if (a[0] == '-') { fprintf(stderr, "Opción inválida: %s\n\n", a); usage(argv[0]); return 1; }
        else if (positional == 0) { level = atoi(a); positional++; }
        else if (positional == 1) { mdl = a; positional++; }
        else { fprintf(stderr, "Argumento sobrante: %s\n", a); return 1; }
    }
    if (level < 1 || level > 16) { fprintf(stderr, "Nivel fuera de rango (1 a 16)\n"); return 1; }

    printf("=== Octree CUDA con grilla inicial de MixedOcTree ===\n");
    printf("Nivel: %d | Modo: %s | Modelo: %s\n", level,
           uniform ? "uniforme" : "adaptativo (balance 2:1)", mdl);

    HostMesh mesh;
    if (!loadMdl(mdl, mesh)) return 1;
    Grid grid;
    if (!buildGrid(mesh, grid)) return 1;
    printf("Malla: %zu vértices, %zu triángulos\n", mesh.v.size(), mesh.t.size());
    printf("Grilla: %d x %d x %d cubos raíz de lado %.6f\n", grid.n[0], grid.n[1], grid.n[2],
           grid.c[0][1] - grid.c[0][0]);

    Result r;
    if (!buildOctree(mesh, grid, level, uniform, quiet, r)) return 1;

    size_t border = 0;
    std::map<int, std::pair<size_t, size_t>> per_level;   // nivel -> (hojas, borde)
    for (const Leaf& l : r.leaves) {
        per_level[l.level].first++;
        if (l.fcount > 0) { per_level[l.level].second++; border++; }
    }

    printf("\n=== Resultado: %zu hojas | Dentro: %zu | Borde: %zu ===\n",
           r.leaves.size(), r.leaves.size() - border, border);
    printf("  Nivel      Hojas      Borde\n");
    for (const auto& kv : per_level)
        printf("  %5d %10zu %10zu\n", kv.first, kv.second.first, kv.second.second);

    printf("\nTiempo de mallado : %.1f ms (grilla %.1f ms + refinamiento %.1f ms)\n",
           r.total_seconds * 1e3, r.grid_seconds * 1e3,
           (r.total_seconds - r.grid_seconds) * 1e3);
    printf("Pico de VRAM      : %.1f MB (buffers propios, sin temporales de Thrust)\n",
           r.peak_bytes / 1048576.0);

    if (oct) { if (!writeOct(oct, grid, r)) return 1; printf("Guardado: %s\n", oct); }
    if (vtk) { if (!writeVtk(vtk, grid, r)) return 1; printf("Guardado: %s\n", vtk); }
    return 0;
}
