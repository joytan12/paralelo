#ifndef COMMON_H
#define COMMON_H

#include <cstddef>
#include <vector>
#include "geom.cuh"

// Máximo de cubos raíz por eje de la grilla inicial.
constexpr int MAX_ROOTS_AXIS = 64;
// Bits por eje en la clave de vecinos (level:5 | x:19 | y:19 | z:19).
constexpr int KEY_AXIS_BITS = 19;

// Grilla inicial: coordenadas de los planos que separan los cubos raíz.
struct Grid {
    int    n[3];                          // cubos raíz por eje
    double c[3][MAX_ROOTS_AXIS + 1];      // n[a] + 1 coordenadas por eje
};

// Hoja del octree. (x,y,z) son coordenadas enteras globales en su nivel:
// x está en [0, grid.n[0] << level). Las caras intersectadas viven en un
// arreglo aparte: faces[fstart .. fstart + fcount). fcount > 0 => borde.
struct Leaf {
    int x, y, z, level;
    int fstart, fcount;
};

// Extensión de la celda `i` del nivel `level` en el eje `a`, por bisección
// recursiva: la misma cuenta (max - min) / 2 + min que hace MixedOcTree.
HD inline void cellAxis(const Grid& g, int a, int i, int level, double& lo, double& hi) {
    const int root = i >> level;
    lo = g.c[a][root];
    hi = g.c[a][root + 1];
    for (int b = level - 1; b >= 0; --b) {
        const double avg = (hi - lo) / 2 + lo;
        if ((i >> b) & 1) lo = avg; else hi = avg;
    }
}

HD inline void cellBounds(const Grid& g, const Leaf& l, V3& lo, V3& hi) {
    cellAxis(g, 0, l.x, l.level, lo.x, hi.x);
    cellAxis(g, 1, l.y, l.level, lo.y, hi.y);
    cellAxis(g, 2, l.z, l.level, lo.z, hi.z);
}

struct HostMesh {
    std::vector<V3>   v;
    std::vector<int3> t;
    std::vector<V3>   tn, vn, en;
    double bmin[3], bmax[3];

    MeshView view() const {
        MeshView m = {v.data(), t.data(), tn.data(), vn.data(), en.data(), (int)t.size()};
        return m;
    }
};

struct LevelRow {
    int    level;
    int    candidates;   // refinados por criterio
    int    balanced;     // refinados además por el balance 2:1
    int    leaves;
    int    border;
    double seconds;
    size_t peak_bytes;
};

struct Result {
    std::vector<Leaf>     leaves;
    std::vector<int>      faces;
    std::vector<LevelRow> rows;
    double grid_seconds  = 0;
    double total_seconds = 0;
    size_t peak_bytes    = 0;
};

// host.cpp
bool loadMdl(const char* path, HostMesh& mesh);
bool buildGrid(const HostMesh& mesh, Grid& grid);
bool writeOct(const char* path, const Grid& grid, const Result& r);
bool writeVtk(const char* path, const Grid& grid, const Result& r);

// octree_mixed.cu
bool buildOctree(const HostMesh& mesh, const Grid& grid, int max_level, bool uniform,
                 bool quiet, Result& out);

#endif // COMMON_H
