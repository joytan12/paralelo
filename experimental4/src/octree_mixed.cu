// ---------------------------------------------------------------------------
// Octree en GPU con la misma lógica de mallado inicial que MixedOcTree.
//
//   grilla inicial -> por nivel: marcar -> balance 2:1 -> subdividir
//
// Las reglas que se replican:
//   * grilla de cubos raíz; las raíces sin triángulos se descartan;
//   * cada octante hereda la lista de triángulos que lo cortan; los hijos solo
//     se prueban contra la lista del padre;
//   * un hijo sin triángulos se conserva solo si isItIn() dice que está
//     dentro; los hijos de un padre sin triángulos se conservan todos;
//   * balance 2:1 por caras y aristas (no por vértices).
// ---------------------------------------------------------------------------
#include "common.h"

#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/transform_reduce.h>

#define CUDA_CHECK(call)                                                     \
    do {                                                                     \
        cudaError_t err = (call);                                            \
        if (err != cudaSuccess) {                                            \
            fprintf(stderr, "CUDA error en %s:%d — %s\n",                   \
                    __FILE__, __LINE__, cudaGetErrorString(err));             \
            exit(EXIT_FAILURE);                                              \
        }                                                                    \
    } while (0)

namespace {

constexpr int THREADS = 128;
inline int blocksFor(long long n) { return (int)((n + THREADS - 1) / THREADS); }

// --------------------------------------------------------------------------
// Reserva de VRAM con contabilidad de los buffers propios.
// --------------------------------------------------------------------------
std::map<void*, size_t> g_allocs;
size_t g_live = 0, g_peak = 0, g_stage_peak = 0;

template <class T> T* dalloc(size_t n) {
    const size_t bytes = (n ? n : 1) * sizeof(T);
    T* p = nullptr;
    const cudaError_t err = cudaMalloc(&p, bytes);
    if (err != cudaSuccess) {
        fprintf(stderr, "Sin VRAM: se pidieron %.1f MB con %.1f MB ya reservados (%s)\n",
                bytes / 1048576.0, g_live / 1048576.0, cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }
    g_allocs[p] = bytes;
    g_live += bytes;
    if (g_live > g_peak) g_peak = g_live;
    if (g_live > g_stage_peak) g_stage_peak = g_live;
    return p;
}

void dfree(void* p) {
    if (!p) return;
    g_live -= g_allocs[p];
    g_allocs.erase(p);
    CUDA_CHECK(cudaFree(p));
}

double now() {
    return std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

// --------------------------------------------------------------------------
// Grilla inicial: cada raíz contra todos los triángulos.
// --------------------------------------------------------------------------
__device__ inline Leaf rootLeaf(const Grid& g, int r) {
    Leaf l;
    l.x = r % g.n[0];
    l.y = (r / g.n[0]) % g.n[1];
    l.z = r / (g.n[0] * g.n[1]);
    l.level = 0;
    l.fstart = l.fcount = 0;
    return l;
}

__global__ void rootTestKernel(Grid g, MeshView m, int total, unsigned char* hit) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    V3 lo, hi;
    cellBounds(g, rootLeaf(g, i / m.ntris), lo, hi);
    hit[i] = intersectsTriangle(m, i % m.ntris, lo, hi) ? 1 : 0;
}

__global__ void rootLeavesKernel(Grid g, int nroots, int ntris, const int* pairs, int npairs,
                                 Leaf* leaves) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= nroots) return;
    // pairs está ordenado: rango de esta raíz por búsqueda binaria.
    auto lower = [&](int value) {
        int a = 0, b = npairs;
        while (a < b) { const int c = (a + b) / 2; if (pairs[c] < value) a = c + 1; else b = c; }
        return a;
    };
    Leaf l = rootLeaf(g, r);
    l.fstart = lower(r * ntris);
    l.fcount = lower((r + 1) * ntris) - l.fstart;
    leaves[r] = l;
}

__global__ void moduloKernel(int* values, int n, int mod) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) values[i] %= mod;
}

// --------------------------------------------------------------------------
// Marcado y balance 2:1.
// --------------------------------------------------------------------------
__host__ __device__ inline unsigned long long leafKey(int level, int x, int y, int z) {
    return ((unsigned long long)level << (3 * KEY_AXIS_BITS)) |
           ((unsigned long long)x << (2 * KEY_AXIS_BITS)) |
           ((unsigned long long)y << KEY_AXIS_BITS) |
           (unsigned long long)z;
}

__global__ void markKernel(const Leaf* leaves, int n, int max_level, bool uniform, int* split) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    split[i] = (leaves[i].level < max_level && (uniform || leaves[i].fcount > 0)) ? 1 : 0;
}

__global__ void keysKernel(const Leaf* leaves, int n, unsigned long long* keys, int* index) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const Leaf l = leaves[i];
    keys[i] = leafKey(l.level, l.x, l.y, l.z);
    index[i] = i;
}

// Si una hoja de nivel a se divide, toda hoja de nivel a-1 que comparta con
// ella una cara o una arista (o parte de ellas) también debe dividirse.
__global__ void balanceKernel(Grid g, const Leaf* leaves, int n, const unsigned long long* keys,
                              const int* index, int* split, int* changed) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || split[i] == 0) return;
    const Leaf l = leaves[i];
    if (l.level == 0) return;

    for (int dx = -1; dx <= 1; dx++)
    for (int dy = -1; dy <= 1; dy++)
    for (int dz = -1; dz <= 1; dz++) {
        const int axes = (dx != 0) + (dy != 0) + (dz != 0);
        if (axes == 0 || axes == 3) continue;     // 3 ejes = solo un vértice
        const int x = l.x + dx, y = l.y + dy, z = l.z + dz;
        if (x < 0 || y < 0 || z < 0 || x >= (g.n[0] << l.level) ||
            y >= (g.n[1] << l.level) || z >= (g.n[2] << l.level)) continue;
        const int cx = x >> 1, cy = y >> 1, cz = z >> 1;
        if (cx == (l.x >> 1) && cy == (l.y >> 1) && cz == (l.z >> 1)) continue;

        const unsigned long long key = leafKey(l.level - 1, cx, cy, cz);
        int a = 0, b = n;
        while (a < b) { const int c = (a + b) / 2; if (keys[c] < key) a = c + 1; else b = c; }
        if (a < n && keys[a] == key && atomicExch(&split[index[a]], 1) == 0)
            atomicExch(changed, 1);
    }
}

// --------------------------------------------------------------------------
// Subdivisión.
// --------------------------------------------------------------------------
__host__ __device__ inline Leaf childOf(const Leaf& p, int c) {
    Leaf l;
    l.x = p.x * 2 + (c & 1);
    l.y = p.y * 2 + ((c >> 1) & 1);
    l.z = p.z * 2 + ((c >> 2) & 1);
    l.level = p.level + 1;
    l.fstart = l.fcount = 0;
    return l;
}

// Último padre cuyo desplazamiento es <= p (los padres sin caras se saltan).
__device__ inline int ownerOf(const int* off, int nparents, int p) {
    int a = 0, b = nparents;
    while (a < b) { const int c = (a + b) / 2; if (off[c] <= p) a = c + 1; else b = c; }
    return a - 1;
}

// Un hilo por par (padre, cara): máscara con los hijos que la cara corta.
__global__ void pairTestKernel(Grid g, MeshView m, const Leaf* parents, int nparents,
                               const int* off, int npairs, const int* faces,
                               unsigned char* mask) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= npairs) return;
    const int s = ownerOf(off, nparents, p);
    const Leaf parent = parents[s];
    const int f = faces[parent.fstart + (p - off[s])];

    V3 lo, hi;
    cellBounds(g, parent, lo, hi);
    const V3 mid = v3((hi.x - lo.x) / 2 + lo.x, (hi.y - lo.y) / 2 + lo.y,
                      (hi.z - lo.z) / 2 + lo.z);
    unsigned char bits = 0;
    for (int c = 0; c < 8; c++) {
        const V3 a = v3((c & 1) ? mid.x : lo.x, (c & 2) ? mid.y : lo.y, (c & 4) ? mid.z : lo.z);
        const V3 b = v3((c & 1) ? hi.x : mid.x, (c & 2) ? hi.y : mid.y, (c & 4) ? hi.z : mid.z);
        if (intersectsTriangle(m, f, a, b)) bits |= (unsigned char)(1 << c);
    }
    mask[p] = bits;
}

struct PopCount {
    __host__ __device__ long long operator()(unsigned char v) const {
        long long n = 0;
        for (int c = 0; c < 8; c++) n += (v >> c) & 1;
        return n;
    }
};

__global__ void bitKernel(const unsigned char* mask, int npairs, int c, int* bit) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < npairs) bit[p] = (mask[p] >> c) & 1;
    else if (p == npairs) bit[p] = 0;     // centinela para el scan
}

__global__ void childRangeKernel(const Leaf* parents, int nparents, const int* off,
                                 const int* pos, int c, int base, int* start, int* count) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= nparents) return;
    const int first = off[s], last = off[s] + parents[s].fcount;
    start[s * 8 + c] = base + pos[first];
    count[s * 8 + c] = pos[last] - pos[first];
}

__global__ void scatterFacesKernel(const Leaf* parents, int nparents, const int* off,
                                   int npairs, const int* faces, const unsigned char* mask,
                                   const int* pos, int c, int base, int* out) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= npairs || !((mask[p] >> c) & 1)) return;
    const int s = ownerOf(off, nparents, p);
    out[base + pos[p]] = faces[parents[s].fstart + (p - off[s])];
}

// ¿Se conserva cada hijo?
__global__ void keepKernel(Grid g, MeshView m, const Leaf* parents, int nchildren,
                           const int* faces, const int* count, int* keep) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nchildren) return;
    const Leaf parent = parents[i / 8];
    if (parent.fcount == 0 || count[i] > 0) { keep[i] = 1; return; }
    V3 lo, hi;
    cellBounds(g, childOf(parent, i % 8), lo, hi);
    keep[i] = isItIn(m, faces + parent.fstart, parent.fcount, lo, hi) ? 1 : 0;
}

__global__ void writeChildrenKernel(const Leaf* parents, int nchildren, const int* keep,
                                    const int* keep_pos, const int* start, const int* count,
                                    Leaf* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nchildren || !keep[i]) return;
    Leaf l = childOf(parents[i / 8], i % 8);
    l.fstart = count[i] > 0 ? start[i] : 0;
    l.fcount = count[i];
    out[keep_pos[i]] = l;
}

__global__ void offsetsKernel(const Leaf* parents, int n, int* fcount) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) fcount[i] = parents[i].fcount;
}

// --------------------------------------------------------------------------
// Predicados.
// --------------------------------------------------------------------------
struct IsOne  { __host__ __device__ bool operator()(int s) const { return s == 1; } };
struct IsZero { __host__ __device__ bool operator()(int s) const { return s == 0; } };
struct IsHit  { __host__ __device__ bool operator()(unsigned char h) const { return h != 0; } };
struct IsBorder { __host__ __device__ bool operator()(const Leaf& l) const { return l.fcount > 0; } };

template <class T> thrust::device_ptr<T> dp(T* p) { return thrust::device_ptr<T>(p); }

struct State {
    Leaf* leaves = nullptr;
    int*  faces  = nullptr;
    int   nleaves = 0;
    int   nfaces  = 0;
};

// Construye la grilla inicial y descarta las raíces que no cortan la malla.
void initialGrid(const Grid& g, const MeshView& m, State& st) {
    const int nroots = g.n[0] * g.n[1] * g.n[2];
    const long long total_ll = (long long)nroots * m.ntris;
    if (total_ll > INT_MAX / 2) {
        fprintf(stderr, "Grilla inicial demasiado grande (%lld pares raíz-triángulo)\n", total_ll);
        exit(EXIT_FAILURE);
    }
    const int total = (int)total_ll;

    unsigned char* hit = dalloc<unsigned char>(total);
    rootTestKernel<<<blocksFor(total), THREADS>>>(g, m, total, hit);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    const int npairs = (int)thrust::count_if(thrust::device, dp(hit), dp(hit) + total, IsHit());
    int* index = dalloc<int>(total);
    thrust::sequence(thrust::device, dp(index), dp(index) + total);
    st.faces = dalloc<int>(npairs);
    thrust::copy_if(thrust::device, dp(index), dp(index) + total, dp(hit), dp(st.faces), IsHit());
    dfree(index);
    dfree(hit);

    Leaf* roots = dalloc<Leaf>(nroots);
    rootLeavesKernel<<<blocksFor(nroots), THREADS>>>(g, nroots, m.ntris, st.faces, npairs, roots);
    CUDA_CHECK(cudaGetLastError());
    moduloKernel<<<blocksFor(npairs), THREADS>>>(st.faces, npairs, m.ntris);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    st.leaves = dalloc<Leaf>(nroots);
    st.nleaves = (int)(thrust::copy_if(thrust::device, dp(roots), dp(roots) + nroots,
                                       dp(st.leaves), IsBorder()) - dp(st.leaves));
    st.nfaces = npairs;
    dfree(roots);
}

// Aplica un nivel de refinamiento. Devuelve false si no había nada que dividir.
bool refineStep(const Grid& g, const MeshView& m, int max_level, bool uniform,
                State& st, LevelRow& row) {
    const int n = st.nleaves;
    int* split = dalloc<int>(n);
    markKernel<<<blocksFor(n), THREADS>>>(st.leaves, n, max_level, uniform, split);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    row.candidates = (int)thrust::count(thrust::device, dp(split), dp(split) + n, 1);
    row.balanced = 0;
    if (row.candidates == 0) { dfree(split); return false; }

    // 1) Balance 2:1 (solo adaptativo), hasta que no aparezcan marcas nuevas.
    if (!uniform) {
        unsigned long long* keys = dalloc<unsigned long long>(n);
        int* index = dalloc<int>(n);
        keysKernel<<<blocksFor(n), THREADS>>>(st.leaves, n, keys, index);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        thrust::sort_by_key(thrust::device, dp(keys), dp(keys) + n, dp(index));

        int* changed = dalloc<int>(1);
        int flag = 1;
        while (flag) {
            CUDA_CHECK(cudaMemset(changed, 0, sizeof(int)));
            balanceKernel<<<blocksFor(n), THREADS>>>(g, st.leaves, n, keys, index, split, changed);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(&flag, changed, sizeof(int), cudaMemcpyDeviceToHost));
        }
        dfree(changed);
        dfree(index);
        dfree(keys);
    }

    const int nsplit = (int)thrust::count(thrust::device, dp(split), dp(split) + n, 1);
    row.balanced = nsplit - row.candidates;
    const int nkeep_old = n - nsplit;
    if ((long long)nkeep_old + 8LL * nsplit > INT_MAX / 8) {
        fprintf(stderr, "Demasiadas hojas para este nivel\n");
        exit(EXIT_FAILURE);
    }

    // 2) Separar padres a dividir y hojas que se conservan.
    Leaf* parents = dalloc<Leaf>(nsplit);
    Leaf* old = dalloc<Leaf>(nkeep_old);
    thrust::copy_if(thrust::device, dp(st.leaves), dp(st.leaves) + n, dp(split), dp(parents), IsOne());
    thrust::copy_if(thrust::device, dp(st.leaves), dp(st.leaves) + n, dp(split), dp(old), IsZero());
    dfree(split);
    dfree(st.leaves);
    st.leaves = nullptr;

    // En ambos modos las hojas que no se dividen no tienen caras: solo hay que
    // conservar la lista de caras de los hijos.
    if (thrust::count_if(thrust::device, dp(old), dp(old) + nkeep_old, IsBorder()) != 0) {
        fprintf(stderr, "Error interno: quedó una hoja de borde sin refinar\n");
        exit(EXIT_FAILURE);
    }

    // 3) Probar cada cara del padre contra sus 8 hijos.
    int* off = dalloc<int>(nsplit);
    offsetsKernel<<<blocksFor(nsplit), THREADS>>>(parents, nsplit, off);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    const long long npairs_ll = thrust::reduce(thrust::device, dp(off), dp(off) + nsplit, 0LL);
    if (npairs_ll > INT_MAX / 8) {
        fprintf(stderr, "Demasiados pares padre-cara (%lld)\n", npairs_ll);
        exit(EXIT_FAILURE);
    }
    const int npairs = (int)npairs_ll;
    thrust::exclusive_scan(thrust::device, dp(off), dp(off) + nsplit, dp(off));

    unsigned char* mask = dalloc<unsigned char>(npairs);
    if (npairs > 0) {
        pairTestKernel<<<blocksFor(npairs), THREADS>>>(g, m, parents, nsplit, off, npairs,
                                                       st.faces, mask);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    const long long out_ll = thrust::transform_reduce(thrust::device, dp(mask), dp(mask) + npairs,
                                                      PopCount(), 0LL, thrust::plus<long long>());
    if (out_ll > INT_MAX / 2) {
        fprintf(stderr, "Demasiadas caras heredadas (%lld)\n", out_ll);
        exit(EXIT_FAILURE);
    }

    // 4) Compactar la lista de caras de cada hijo (conserva el orden).
    const int nchildren = nsplit * 8;
    int* new_faces = dalloc<int>((size_t)out_ll);
    int* start = dalloc<int>(nchildren);
    int* count = dalloc<int>(nchildren);
    int* pos = dalloc<int>((size_t)npairs + 1);
    int base = 0;
    for (int c = 0; c < 8; c++) {
        bitKernel<<<blocksFor(npairs + 1), THREADS>>>(mask, npairs, c, pos);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        thrust::exclusive_scan(thrust::device, dp(pos), dp(pos) + npairs + 1, dp(pos));
        childRangeKernel<<<blocksFor(nsplit), THREADS>>>(parents, nsplit, off, pos, c, base,
                                                         start, count);
        CUDA_CHECK(cudaGetLastError());
        if (npairs > 0) {
            scatterFacesKernel<<<blocksFor(npairs), THREADS>>>(parents, nsplit, off, npairs,
                                                               st.faces, mask, pos, c, base,
                                                               new_faces);
            CUDA_CHECK(cudaGetLastError());
        }
        int total = 0;
        CUDA_CHECK(cudaMemcpy(&total, pos + npairs, sizeof(int), cudaMemcpyDeviceToHost));
        base += total;
    }
    dfree(pos);
    dfree(mask);
    dfree(off);

    // 5) Decidir qué hijos se conservan (dentro/fuera) y escribirlos.
    int* keep = dalloc<int>(nchildren);
    int* keep_pos = dalloc<int>(nchildren);
    keepKernel<<<blocksFor(nchildren), THREADS>>>(g, m, parents, nchildren, st.faces, count, keep);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    const int nkept = (int)thrust::reduce(thrust::device, dp(keep), dp(keep) + nchildren, 0);
    thrust::exclusive_scan(thrust::device, dp(keep), dp(keep) + nchildren, dp(keep_pos));

    Leaf* leaves = dalloc<Leaf>((size_t)nkeep_old + nkept);
    CUDA_CHECK(cudaMemcpy(leaves, old, (size_t)nkeep_old * sizeof(Leaf), cudaMemcpyDeviceToDevice));
    writeChildrenKernel<<<blocksFor(nchildren), THREADS>>>(parents, nchildren, keep, keep_pos,
                                                           start, count, leaves + nkeep_old);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    dfree(keep_pos);
    dfree(keep);
    dfree(count);
    dfree(start);
    dfree(old);
    dfree(parents);
    dfree(st.faces);

    st.leaves = leaves;
    st.faces = new_faces;
    st.nleaves = nkeep_old + nkept;
    st.nfaces = (int)out_ll;
    return true;
}

}  // namespace

bool buildOctree(const HostMesh& mesh, const Grid& grid, int max_level, bool uniform,
                 bool quiet, Result& out) {
    for (int a = 0; a < 3; a++) {
        if (((long long)grid.n[a] << max_level) > (1LL << KEY_AXIS_BITS)) {
            fprintf(stderr, "Nivel %d demasiado profundo para esta grilla\n", max_level);
            return false;
        }
    }

    CUDA_CHECK(cudaFree(0));   // crea el contexto fuera de la medición

    // Subir la malla preprocesada (fuera de la medición, como la carga en la
    // referencia).
    V3* d_v = dalloc<V3>(mesh.v.size());
    int3* d_t = dalloc<int3>(mesh.t.size());
    V3* d_tn = dalloc<V3>(mesh.tn.size());
    V3* d_vn = dalloc<V3>(mesh.vn.size());
    V3* d_en = dalloc<V3>(mesh.en.size());
    CUDA_CHECK(cudaMemcpy(d_v, mesh.v.data(), mesh.v.size() * sizeof(V3), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_t, mesh.t.data(), mesh.t.size() * sizeof(int3), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tn, mesh.tn.data(), mesh.tn.size() * sizeof(V3), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vn, mesh.vn.data(), mesh.vn.size() * sizeof(V3), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_en, mesh.en.data(), mesh.en.size() * sizeof(V3), cudaMemcpyHostToDevice));
    const MeshView m = {d_v, d_t, d_tn, d_vn, d_en, (int)mesh.t.size()};
    CUDA_CHECK(cudaDeviceSynchronize());

    const double t0 = now();
    State st;
    initialGrid(grid, m, st);
    CUDA_CHECK(cudaDeviceSynchronize());
    out.grid_seconds = now() - t0;
    if (!quiet)
        printf("Grilla inicial: %d de %d cubos raíz cortan la malla (%.1f ms)\n",
               st.nleaves, grid.n[0] * grid.n[1] * grid.n[2], out.grid_seconds * 1e3);

    for (int level = 1; level <= max_level && st.nleaves > 0; level++) {
        g_stage_peak = g_live;
        const double t = now();
        LevelRow row = {};
        row.level = level;
        if (!refineStep(grid, m, max_level, uniform, st, row)) break;
        CUDA_CHECK(cudaDeviceSynchronize());
        row.seconds = now() - t;
        row.leaves = st.nleaves;
        row.peak_bytes = g_stage_peak;
        out.rows.push_back(row);
        if (!quiet)
            printf("  Nivel %d: padres %d (+%d por balance) -> %d hojas (%.1f ms)\n",
                   level, row.candidates, row.balanced, row.leaves, row.seconds * 1e3);
    }
    out.total_seconds = now() - t0;
    out.peak_bytes = g_peak;

    // Los conteos de borde por nivel se omiten del tiempo: el final es el que
    // importa y se calcula al copiar el resultado.
    out.leaves.resize(st.nleaves);
    out.faces.resize(st.nfaces);
    CUDA_CHECK(cudaMemcpy(out.leaves.data(), st.leaves, (size_t)st.nleaves * sizeof(Leaf),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(out.faces.data(), st.faces, (size_t)st.nfaces * sizeof(int),
                          cudaMemcpyDeviceToHost));

    dfree(st.leaves);
    dfree(st.faces);
    dfree(d_v);
    dfree(d_t);
    dfree(d_tn);
    dfree(d_vn);
    dfree(d_en);
    return true;
}
