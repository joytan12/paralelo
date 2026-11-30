// ---------------------------------------------------------------------------
// Parte de host: lectura del .mdl, preproceso de la malla, grilla inicial y
// escritura de salidas.
//
// loadMdl, el preproceso de pseudo-normales y buildGrid reproducen
// Services::ReadMdlMesh, TriMesh y GridMesher de Mix-mesher
// (Copyright (C) 2013-2017 Claudio Lobos, GNU GPL v3 o posterior).
// ---------------------------------------------------------------------------
#include "common.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>

static V3 normalized(V3 a) {
    const double n = norm(a);
    if (n != 0) { a.x /= n; a.y /= n; a.z /= n; }
    else a = v3(0, 0, 0);
    return a;
}

// Normales y pseudo-normales como en el constructor de TriMesh.
static void preprocess(HostMesh& m) {
    const int nv = (int)m.v.size(), nt = (int)m.t.size();

    m.tn.resize(nt);
    for (int i = 0; i < nt; i++)
        m.tn[i] = cross(m.v[m.t[i].y] - m.v[m.t[i].x], m.v[m.t[i].z] - m.v[m.t[i].x]);

    // Pseudo-normal por vértice: suma de normales ponderadas por el ángulo.
    std::vector<std::vector<int>> per_node(nv);
    for (int i = 0; i < nt; i++) {
        per_node[m.t[i].x].push_back(i);
        per_node[m.t[i].y].push_back(i);
        per_node[m.t[i].z].push_back(i);
    }
    m.vn.assign(nv, v3(0, 0, 0));
    for (int i = 0; i < nv; i++) {
        for (int f : per_node[i]) {
            const int idx[3] = {m.t[f].x, m.t[f].y, m.t[f].z};
            const int l = (i == idx[0]) ? 0 : (i == idx[1]) ? 1 : 2;
            const V3 a = m.v[idx[(l + 1) % 3]] - m.v[idx[l]];
            const V3 b = m.v[idx[(l + 2) % 3]] - m.v[idx[l]];
            const double angle = acos(dot(a, b) / (norm(a) * norm(b)));
            m.vn[i] = m.vn[i] + scale(m.tn[f], angle);
        }
        if (!per_node[i].empty()) m.vn[i] = normalized(m.vn[i]);
    }

    // Pseudo-normal por arista, en el orden (0,1), (1,2), (0,2).
    std::map<std::pair<int, int>, std::vector<int>> edges;
    auto key = [](int a, int b) { return std::make_pair(std::min(a, b), std::max(a, b)); };
    auto add = [&](int a, int b, int f) {
        std::vector<int>& faces = edges[key(a, b)];
        if (std::find(faces.begin(), faces.end(), f) == faces.end()) faces.push_back(f);
    };
    for (int i = 0; i < nt; i++) {
        add(m.t[i].x, m.t[i].y, i);
        add(m.t[i].y, m.t[i].z, i);
        add(m.t[i].x, m.t[i].z, i);
    }
    m.en.resize((size_t)nt * 3);
    for (int i = 0; i < nt; i++) {
        const std::pair<int, int> e[3] = {key(m.t[i].x, m.t[i].y), key(m.t[i].y, m.t[i].z),
                                          key(m.t[i].x, m.t[i].z)};
        for (int j = 0; j < 3; j++) {
            int other = 0;  // arista de borde: SurfEdge::getOtherFace devuelve 0
            for (int f : edges[e[j]])
                if (f != i) { other = f; break; }
            m.en[(size_t)i * 3 + j] = normalized(m.tn[i] + m.tn[other]);
        }
    }
}

bool loadMdl(const char* path, HostMesh& mesh) {
    FILE* file = fopen(path, "r");
    if (!file) { fprintf(stderr, "No existe el archivo %s\n", path); return false; }

    char word[256];
    auto seek = [&](const char* tag) {
        while (fscanf(file, "%255s", word) != EOF)
            if (!strcmp(word, tag)) return true;
        return false;
    };

    unsigned count = 0;
    if (!seek("ARRAY1<POINT3D>]") || fscanf(file, "%u", &count) != 1 || count == 0) {
        fprintf(stderr, "%s: no se encontraron vértices\n", path);
        fclose(file);
        return false;
    }
    mesh.v.resize(count);
    for (unsigned i = 0; i < count; i++) {
        double c[3];
        for (int a = 0; a < 3; a++) {
            if (fscanf(file, "%255s", word) != 1) { fclose(file); return false; }
            c[a] = atof(word);
        }
        mesh.v[i] = v3(c[0], c[1], c[2]);
    }

    if (!seek("ARRAY1<STRING>]") || fscanf(file, "%u", &count) != 1 || count == 0) {
        fprintf(stderr, "%s: no se encontraron caras\n", path);
        fclose(file);
        return false;
    }
    mesh.t.resize(count);
    for (unsigned i = 0; i < count; i++) {
        unsigned f[3];
        int dust[3];
        if (fscanf(file, "%u %u %u %d %d %d", &f[0], &f[1], &f[2],
                   &dust[0], &dust[1], &dust[2]) != 6 ||
            f[0] >= mesh.v.size() || f[1] >= mesh.v.size() || f[2] >= mesh.v.size()) {
            fprintf(stderr, "%s: cara %u inválida\n", path, i);
            fclose(file);
            return false;
        }
        mesh.t[i] = make_int3((int)f[0], (int)f[1], (int)f[2]);
    }
    fclose(file);

    for (int a = 0; a < 3; a++) {
        const double first = a == 0 ? mesh.v[0].x : a == 1 ? mesh.v[0].y : mesh.v[0].z;
        mesh.bmin[a] = mesh.bmax[a] = first;
        for (const V3& p : mesh.v) {
            const double c = a == 0 ? p.x : a == 1 ? p.y : p.z;
            mesh.bmin[a] = std::min(mesh.bmin[a], c);
            mesh.bmax[a] = std::max(mesh.bmax[a], c);
        }
    }
    preprocess(mesh);
    return true;
}

// GridMesher::generateVector
static std::vector<double> generateVector(double min, double max, double step) {
    std::vector<double> pos, neg;
    const double delta = max - min;
    const double middle = min + delta / 2;
    int exp;
    const double mantissa = frexp(delta / step, &exp);
    double pos_start, neg_start;
    if (mantissa < 0.55 || mantissa > 0.97) {
        pos_start = middle + step / 2;
        neg_start = middle - step / 2;
        pos.push_back(pos_start);
        neg.push_back(neg_start);
    } else {
        pos_start = neg_start = middle;
        pos.push_back(pos_start);
    }
    while (pos_start < max) {
        pos_start += step;
        pos.push_back(pos_start);
        neg_start -= step;
        neg.push_back(neg_start);
    }
    std::vector<double> out(neg.rbegin(), neg.rend());
    out.insert(out.end(), pos.begin(), pos.end());
    return out;
}

// GridMesher::generatePoints: cubos de lado 1.01 * (lado menor de la caja).
bool buildGrid(const HostMesh& mesh, Grid& grid) {
    double d[3];
    for (int a = 0; a < 3; a++) d[a] = mesh.bmax[a] - mesh.bmin[a];
    double step = std::min(d[0], std::min(d[1], d[2]));
    step *= 1.01;
    if (!(step > 0)) { fprintf(stderr, "La malla es plana: no hay grilla\n"); return false; }

    for (int a = 0; a < 3; a++) {
        if (d[a] / step > MAX_ROOTS_AXIS - 2) {
            fprintf(stderr, "Dominio demasiado alargado: más de %d cubos raíz por eje\n",
                    MAX_ROOTS_AXIS);
            return false;
        }
        const std::vector<double> c = generateVector(mesh.bmin[a], mesh.bmax[a], step);
        if (c.size() < 2 || (int)c.size() > MAX_ROOTS_AXIS + 1) {
            fprintf(stderr, "Grilla inicial inválida en el eje %d\n", a);
            return false;
        }
        grid.n[a] = (int)c.size() - 1;
        for (size_t i = 0; i < c.size(); i++) grid.c[a][i] = c[i];
    }
    return true;
}

// --------------------------------------------------------------------------
// .oct con el mismo formato que MixedOcTree (sin aristas y con 8 puntos
// propios por octante), para compararlo hoja por hoja y poder usar
// tools/oct_to_vtk.
// --------------------------------------------------------------------------
static const int CORNER[8][3] = {{0,0,0},{0,0,1},{1,0,1},{1,0,0},
                                 {0,1,0},{0,1,1},{1,1,1},{1,1,0}};

bool writeOct(const char* path, const Grid& grid, const Result& r) {
    FILE* f = fopen(path, "w");
    if (!f) { fprintf(stderr, "No se pudo escribir %s\n", path); return false; }

    const size_t no = r.leaves.size();
    fprintf(f, "%zu 0 %zu\n\n", no * 8, no);
    for (const Leaf& l : r.leaves) {
        V3 lo, hi;
        cellBounds(grid, l, lo, hi);
        for (int c = 0; c < 8; c++)
            fprintf(f, "%+1.8E  %+1.8E  %+1.8E\n", CORNER[c][0] ? hi.x : lo.x,
                    CORNER[c][1] ? hi.y : lo.y, CORNER[c][2] ? hi.z : lo.z);
    }
    fprintf(f, "\n\n");
    for (size_t i = 0; i < no; i++) {
        const Leaf& l = r.leaves[i];
        fprintf(f, "8");
        for (int c = 0; c < 8; c++) fprintf(f, " %zu", i * 8 + c);
        fprintf(f, " %d\n%d", l.level, l.fcount);
        for (int k = 0; k < l.fcount; k++) fprintf(f, " %d", r.faces[(size_t)l.fstart + k]);
        fprintf(f, "\n");
    }
    const bool ok = !ferror(f);
    return fclose(f) == 0 && ok;
}

// VTK Legacy binario (big-endian) con state (1 dentro, 2 borde) y level.
static void put32(std::vector<unsigned char>& b, uint32_t u) {
    b.push_back(u >> 24); b.push_back(u >> 16); b.push_back(u >> 8); b.push_back(u);
}
static void putFloat(std::vector<unsigned char>& b, float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    put32(b, u);
}
static void flush(FILE* f, std::vector<unsigned char>& b, bool force = false) {
    if (b.size() >= (1u << 20) || (force && !b.empty())) {
        fwrite(b.data(), 1, b.size(), f);
        b.clear();
    }
}

bool writeVtk(const char* path, const Grid& grid, const Result& r) {
    FILE* f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "No se pudo escribir %s\n", path); return false; }

    // Orden de esquinas de VTK_HEXAHEDRON.
    static const int V[8][3] = {{0,0,0},{1,0,0},{1,1,0},{0,1,0},
                                {0,0,1},{1,0,1},{1,1,1},{0,1,1}};
    const size_t n = r.leaves.size();
    std::vector<unsigned char> b;

    fprintf(f, "# vtk DataFile Version 3.0\nOctree con grilla inicial de MixedOcTree\n"
               "BINARY\nDATASET UNSTRUCTURED_GRID\nPOINTS %zu float\n", n * 8);
    for (const Leaf& l : r.leaves) {
        V3 lo, hi;
        cellBounds(grid, l, lo, hi);
        for (int c = 0; c < 8; c++) {
            putFloat(b, (float)(V[c][0] ? hi.x : lo.x));
            putFloat(b, (float)(V[c][1] ? hi.y : lo.y));
            putFloat(b, (float)(V[c][2] ? hi.z : lo.z));
        }
        flush(f, b);
    }
    flush(f, b, true);

    fprintf(f, "\nCELLS %zu %zu\n", n, n * 9);
    for (size_t i = 0; i < n; i++) {
        put32(b, 8);
        for (int c = 0; c < 8; c++) put32(b, (uint32_t)(i * 8 + c));
        flush(f, b);
    }
    flush(f, b, true);

    fprintf(f, "\nCELL_TYPES %zu\n", n);
    for (size_t i = 0; i < n; i++) { put32(b, 12); flush(f, b); }
    flush(f, b, true);

    fprintf(f, "\nCELL_DATA %zu\nSCALARS state int 1\nLOOKUP_TABLE default\n", n);
    for (const Leaf& l : r.leaves) { put32(b, l.fcount > 0 ? 2 : 1); flush(f, b); }
    flush(f, b, true);

    fprintf(f, "\nSCALARS level int 1\nLOOKUP_TABLE default\n");
    for (const Leaf& l : r.leaves) { put32(b, (uint32_t)l.level); flush(f, b); }
    flush(f, b, true);

    fprintf(f, "\n");
    const bool ok = !ferror(f);
    return fclose(f) == 0 && ok;
}
