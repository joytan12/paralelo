// Verificación exacta de mallas Octree exportadas en VTK Legacy (ASCII o BINARY).
//
//   verificar_vtk balance  modelo.mdl a.vtk          2:1 (cara, arista, vértice) y solapes
//   verificar_vtk comparar modelo.mdl a.vtk b.vtk    igualdad hoja por hoja
//   verificar_vtk geometria modelo.mdl a.vtk [n]     clasificación frente a la
//       geometría exacta de un caso controlado: la malla es un poliedro convexo
//       o, si se da n, una cáscara cuyo borde exterior son los n primeros
//       triángulos y el interior (hueco) los restantes, ambos convexos
//
// Cada hoja se convierte a (nivel, i, j, k) enteros respecto del cubo raíz, de
// modo que la vecindad no depende de ninguna tolerancia de punto flotante.
// Código de salida: 0 = cumple / idénticas, 2 = no, 1 = error.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void die(const char* msg) { fprintf(stderr, "Error: %s\n", msg); exit(1); }

// Cubo raíz, calculado como lo hace el cargador: centro de la caja de la malla
// y medio lado igual a la mitad del lado mayor.
static double ROOT_MIN[3], ROOT_SIDE;

static void loadRoot(const char* path) {
    FILE* fp = fopen(path, "r");
    if (!fp) die("no se pudo abrir la malla");
    char line[256];
    float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f};
    int total = 0, n = 0;
    bool in = false;
    while (fgets(line, sizeof line, fp)) {
        if (strstr(line, "[Vertices,")) { in = true; if (fgets(line, sizeof line, fp)) total = atoi(line); continue; }
        if (in && line[0] == '[') in = false;
        float v[3];
        if (in && n < total && sscanf(line, "%f %f %f", &v[0], &v[1], &v[2]) == 3) {
            for (int a = 0; a < 3; a++) { lo[a] = std::min(lo[a], v[a]); hi[a] = std::max(hi[a], v[a]); }
            n++;
        }
    }
    fclose(fp);
    if (!n || n != total) die("no se leyeron todos los vertices");
    float h = 0;
    for (int a = 0; a < 3; a++) h = std::max(h, (hi[a] - lo[a]) * 0.5f);
    h *= 1.05f;  // mismo margen que loadMDL
    ROOT_SIDE = 2.0 * h;
    for (int a = 0; a < 3; a++) ROOT_MIN[a] = (double)((lo[a] + hi[a]) * 0.5f) - h;
}

static uint64_t makeKey(int level, uint64_t i, uint64_t j, uint64_t k) {
    return (uint64_t)level << 57 | i << 38 | j << 19 | k;
}

struct Leaf {
    uint64_t key; uint8_t state;
    bool operator<(const Leaf& o) const { return key < o.key; }
};

static uint32_t be32(FILE* fp) {
    unsigned char b[4];
    if (fread(b, 1, 4, fp) != 4) die("VTK truncado");
    return (uint32_t)b[0] << 24 | (uint32_t)b[1] << 16 | (uint32_t)b[2] << 8 | b[3];
}

static std::string readLine(FILE* fp) {
    std::string s; int c;
    while ((c = getc(fp)) != EOF && c != '\n') if (c != '\r') s += (char)c;
    return s;
}
static std::string nextLine(FILE* fp) {
    std::string s;
    while (s.empty() && !feof(fp)) s = readLine(fp);
    return s;
}

static std::vector<Leaf> loadVTK(const char* path) {
    FILE* fp = fopen(path, "rb");
    if (!fp) die("no se pudo abrir el VTK");
    static char buf[1 << 22];
    setvbuf(fp, buf, _IOFBF, sizeof buf);
    nextLine(fp); nextLine(fp);
    const bool bin = nextLine(fp) == "BINARY";
    nextLine(fp);
    long long npts = 0;
    if (sscanf(nextLine(fp).c_str(), "POINTS %lld", &npts) != 1 || npts % 8) die("POINTS");
    const long long n = npts / 8;

    // Ambos escritores emiten los 8 vértices de cada hoja de forma consecutiva.
    struct Box { float lo[3], side; };
    std::vector<Box> box(n);
    for (long long c = 0; c < n; c++) {
        float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f};
        for (int p = 0; p < 8; p++) {
            for (int a = 0; a < 3; a++) {
                float v;
                if (bin) { uint32_t u = be32(fp); memcpy(&v, &u, 4); }
                else {
                    char t[64]; int len = 0, ch;
                    do ch = getc_unlocked(fp); while (ch == ' ' || ch == '\n' || ch == '\r');
                    while (ch != EOF && ch != ' ' && ch != '\n' && ch != '\r' && len < 63) {
                        t[len++] = (char)ch; ch = getc_unlocked(fp);
                    }
                    t[len] = 0;
                    v = strtof(t, nullptr);
                }
                lo[a] = std::min(lo[a], v); hi[a] = std::max(hi[a], v);
            }
        }
        for (int a = 0; a < 3; a++) box[c].lo[a] = lo[a];
        box[c].side = hi[0] - lo[0];
    }

    // CELLS y CELL_TYPES se saltan; luego level y state.
    long long m, total;
    if (sscanf(nextLine(fp).c_str(), "CELLS %lld %lld", &m, &total) != 2 || m != n) die("CELLS");
    if (bin) fseeko(fp, total * 4, SEEK_CUR);
    else for (long long c = 0; c < n; c++) nextLine(fp);
    if (sscanf(nextLine(fp).c_str(), "CELL_TYPES %lld", &m) != 1) die("CELL_TYPES");
    if (bin) fseeko(fp, n * 4, SEEK_CUR);
    else for (long long c = 0; c < n; c++) nextLine(fp);
    nextLine(fp);  // CELL_DATA

    std::vector<Leaf> leaves(n);
    if (nextLine(fp).rfind("SCALARS level", 0) != 0) die("falta level");
    nextLine(fp);
    for (long long c = 0; c < n; c++) {
        const int level = bin ? (int)be32(fp) : atoi(nextLine(fp).c_str());
        if (level < 0 || level > 19) die("nivel fuera de rango");
        const double cell = ROOT_SIDE / (double)(1u << level);
        if (std::fabs(box[c].side - cell) > 0.25 * cell) die("el tamaño no concuerda con el nivel");
        uint64_t idx[3];
        for (int a = 0; a < 3; a++) {
            // el centro cae en medio de su celda: robusto frente al redondeo
            const double q = std::floor((box[c].lo[a] + 0.5 * box[c].side - ROOT_MIN[a]) / cell);
            if (q < 0 || q >= (double)(1u << level)) die("celda fuera de la raiz");
            idx[a] = (uint64_t)q;
        }
        leaves[c] = {makeKey(level, idx[0], idx[1], idx[2]), 0};
    }
    std::string s = nextLine(fp);
    if (s.rfind("SCALARS state", 0) == 0) {
        nextLine(fp);
        for (long long c = 0; c < n; c++)
            leaves[c].state = (uint8_t)(bin ? (int)be32(fp) : atoi(nextLine(fp).c_str()));
    }
    fclose(fp);
    std::sort(leaves.begin(), leaves.end());
    return leaves;
}

static int balance(const char* path) {
    std::vector<Leaf> L = loadVTK(path);
    std::vector<uint64_t> keys(L.size());
    for (size_t i = 0; i < L.size(); i++) keys[i] = L[i].key;
    auto has = [&](uint64_t k) { return std::binary_search(keys.begin(), keys.end(), k); };

    long long violations = 0, overlaps = 0;
    for (size_t i = 1; i < keys.size(); i++) if (keys[i] == keys[i - 1]) overlaps++;

    #pragma omp parallel for schedule(dynamic, 4096) reduction(+ : violations, overlaps)
    for (long long c = 0; c < (long long)keys.size(); c++) {
        const uint64_t k = keys[c], mask = (1u << 19) - 1;
        const int level = (int)(k >> 57);
        const long long p[3] = {(long long)(k >> 38 & mask), (long long)(k >> 19 & mask), (long long)(k & mask)};
        for (int l = 0; l < level; l++) {
            const int s = level - l;
            if (has(makeKey(l, p[0] >> s, p[1] >> s, p[2] >> s))) overlaps++;
        }
        if (level < 2) continue;
        uint64_t found[26]; int nf = 0;
        for (int d = 0; d < 27; d++) {
            const long long q[3] = {p[0] + d % 3 - 1, p[1] + d / 3 % 3 - 1, p[2] + d / 9 - 1};
            if (d == 13 || std::min({q[0], q[1], q[2]}) < 0 || std::max({q[0], q[1], q[2]}) >= (1ll << level)) continue;
            for (int l = level - 2; l >= 0; l--) {
                const int s = level - l;
                const uint64_t nk = makeKey(l, q[0] >> s, q[1] >> s, q[2] >> s);
                if (has(nk)) {
                    if (std::find(found, found + nf, nk) == found + nf) found[nf++] = nk;
                    break;
                }
            }
        }
        violations += nf;
    }
    printf("hojas=%zu solapes=%lld violaciones_2a1=%lld\n", keys.size(), overlaps, violations);
    return violations || overlaps ? 2 : 0;
}

static int compare(const char* pa, const char* pb) {
    std::vector<Leaf> a = loadVTK(pa), b = loadVTK(pb);
    long long onlyA = 0, onlyB = 0, state = 0;
    size_t i = 0, j = 0;
    while (i < a.size() || j < b.size()) {
        if (j == b.size() || (i < a.size() && a[i].key < b[j].key)) { onlyA++; i++; }
        else if (i == a.size() || b[j].key < a[i].key) { onlyB++; j++; }
        else { state += a[i].state != b[j].state; i++; j++; }
    }
    printf("hojas_a=%zu hojas_b=%zu solo_a=%lld solo_b=%lld estado_distinto=%lld\n",
           a.size(), b.size(), onlyA, onlyB, state);
    return onlyA || onlyB || state ? 2 : 0;
}

// --------------------------------------------------------------------------
// Casos controlados: clasificación exacta en doble precisión, con un método
// distinto del de los programas (planos de las caras y ejes separadores entre
// la caja y el poliedro completo, en vez de triángulo contra caja y rayo).
// --------------------------------------------------------------------------
typedef std::array<double, 3> V3;
static double dot(const V3& a, const V3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
static V3 sub3(const V3& a, const V3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
static V3 cross(const V3& a, const V3& b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

struct Convex {
    std::vector<V3> v, n, edge;   // vértices, normales exteriores, aristas
    std::vector<double> off;      // n·x = off en cada cara
    double lo[3], hi[3];
};

enum { FUERA = 0, DENTRO = 1, CRUZA = 2 };

static Convex makeConvex(const std::vector<V3>& verts, const std::vector<std::array<int, 3>>& tris,
                         size_t from, size_t to) {
    Convex P;
    std::vector<int> used;
    for (size_t t = from; t < to; t++) for (int k = 0; k < 3; k++) used.push_back(tris[t][k]);
    std::sort(used.begin(), used.end());
    used.erase(std::unique(used.begin(), used.end()), used.end());
    V3 g = {0, 0, 0};
    for (int i : used) { P.v.push_back(verts[i]); for (int a = 0; a < 3; a++) g[a] += verts[i][a] / used.size(); }
    for (int a = 0; a < 3; a++) { P.lo[a] = 1e300; P.hi[a] = -1e300; }
    for (const V3& p : P.v) for (int a = 0; a < 3; a++) { P.lo[a] = std::min(P.lo[a], p[a]); P.hi[a] = std::max(P.hi[a], p[a]); }
    for (size_t t = from; t < to; t++) {
        const V3 &A = verts[tris[t][0]], &B = verts[tris[t][1]], &C = verts[tris[t][2]];
        V3 nn = cross(sub3(B, A), sub3(C, A));
        const double len = std::sqrt(dot(nn, nn));
        if (len == 0) die("triangulo degenerado");
        for (double& c : nn) c /= len;
        if (dot(nn, sub3(g, A)) > 0) for (double& c : nn) c = -c;
        P.n.push_back(nn); P.off.push_back(dot(nn, A));
        const V3* q[3] = {&A, &B, &C};
        for (int k = 0; k < 3; k++) P.edge.push_back(sub3(*q[(k + 1) % 3], *q[k]));
    }
    for (const V3& p : P.v)
        for (size_t f = 0; f < P.n.size(); f++)
            if (dot(P.n[f], p) - P.off[f] > 1e-6 * (P.hi[0] - P.lo[0])) die("la malla no es convexa");
    return P;
}

// Posición de la caja (centro c, medio lado h) respecto del poliedro y el
// margen con que se decide (distancia a la frontera de la decisión).
static int relation(const Convex& P, const V3& c, double h, double& margin) {
    double dmin = 1e300, dmax = -1e300;
    for (int k = 0; k < 8; k++) {
        const V3 p = {c[0] + (k & 1 ? h : -h), c[1] + (k & 2 ? h : -h), c[2] + (k & 4 ? h : -h)};
        double d = -1e300;
        for (size_t f = 0; f < P.n.size(); f++) d = std::max(d, dot(P.n[f], p) - P.off[f]);
        dmin = std::min(dmin, d); dmax = std::max(dmax, d);
    }
    if (dmax < 0) { margin = -dmax; return DENTRO; }
    if (dmin < 0) { margin = std::min(-dmin, dmax); return CRUZA; }
    // Todas las esquinas fuera: la caja corta al poliedro (y por lo tanto a
    // su frontera) salvo que exista un eje separador.
    double best = -1e300;
    for (size_t f = 0; f < P.n.size(); f++) {
        const V3& a = P.n[f];
        best = std::max(best, dot(a, c) - h * (std::fabs(a[0]) + std::fabs(a[1]) + std::fabs(a[2])) - P.off[f]);
    }
    for (int a = 0; a < 3; a++) best = std::max({best, P.lo[a] - (c[a] + h), (c[a] - h) - P.hi[a]});
    for (const V3& e : P.edge) {
        for (int k = 0; k < 3; k++) {
            V3 u = {0, 0, 0}; u[k] = 1;
            V3 a = cross(e, u);
            const double len = std::sqrt(dot(a, a));
            if (len < 1e-12) continue;
            for (double& x : a) x /= len;
            double pmin = 1e300, pmax = -1e300;
            for (const V3& p : P.v) { const double s = dot(a, p); pmin = std::min(pmin, s); pmax = std::max(pmax, s); }
            const double r = h * (std::fabs(a[0]) + std::fabs(a[1]) + std::fabs(a[2])), s = dot(a, c);
            best = std::max({best, pmin - (s + r), (s - r) - pmax});
        }
    }
    if (best > 0) { margin = best; return FUERA; }
    margin = -best;
    return CRUZA;
}

static void loadMesh(const char* path, std::vector<V3>& verts, std::vector<std::array<int, 3>>& tris) {
    FILE* fp = fopen(path, "r");
    if (!fp) die("no se pudo abrir la malla");
    char line[256];
    int sec = 0, nv = 0, nt = 0;
    while (fgets(line, sizeof line, fp)) {
        if (strstr(line, "[Vertices,")) { sec = 1; if (fgets(line, sizeof line, fp)) nv = atoi(line); continue; }
        if (strstr(line, "[Triangles,")) { sec = 2; if (fgets(line, sizeof line, fp)) nt = atoi(line); continue; }
        if (line[0] == '[') { sec = 0; continue; }
        float x, y, z; int i, j, k;
        // mismos valores que ven los programas: coordenadas leídas en float
        if (sec == 1 && (int)verts.size() < nv && sscanf(line, "%f %f %f", &x, &y, &z) == 3) verts.push_back({x, y, z});
        else if (sec == 2 && (int)tris.size() < nt && sscanf(line, "%d %d %d", &i, &j, &k) == 3) tris.push_back({i, j, k});
    }
    fclose(fp);
    if ((int)verts.size() != nv || (int)tris.size() != nt) die("malla incompleta");
}

static int geometry(const char* mdl, const char* path, long long n_outer) {
    std::vector<V3> verts; std::vector<std::array<int, 3>> tris;
    loadMesh(mdl, verts, tris);
    const bool shell = n_outer > 0;
    if (shell && n_outer >= (long long)tris.size()) die("n fuera de rango");
    const Convex outer = makeConvex(verts, tris, 0, shell ? n_outer : tris.size());
    const Convex inner = shell ? makeConvex(verts, tris, n_outer, tris.size()) : Convex();
    // Tolerancia: los programas trabajan en float con coordenadas del orden
    // del tamaño de la raíz; por debajo de esto la decisión es dudosa.
    const double tol = 1e-6 * ROOT_SIDE;

    auto expected = [&](const V3& c, double h, double& margin) {
        double mo, mi = 1e300;
        const int ro = relation(outer, c, h, mo);
        const int ri = shell ? relation(inner, c, h, mi) : FUERA;
        margin = std::min(mo, mi);
        if (ro == CRUZA || ri == CRUZA) return 2;
        return (ro == DENTRO && ri == FUERA) ? 1 : 0;
    };

    std::vector<Leaf> L = loadVTK(path);
    int maxLevel = 0;
    for (const Leaf& f : L) maxLevel = std::max(maxLevel, (int)(f.key >> 57));
    long long wrong = 0, doubtful = 0, borderBelow = 0, byState[3] = {0, 0, 0};
    long long confusion[3][3] = {{0}};
    const uint64_t mask = (1u << 19) - 1;

    #pragma omp parallel for schedule(dynamic, 1024) reduction(+ : wrong, doubtful, borderBelow)
    for (long long i = 0; i < (long long)L.size(); i++) {
        const uint64_t k = L[i].key;
        const int level = (int)(k >> 57);
        const double cell = ROOT_SIDE / (double)(1u << level);
        const uint64_t idx[3] = {k >> 38 & mask, k >> 19 & mask, k & mask};
        V3 c;
        for (int a = 0; a < 3; a++) c[a] = ROOT_MIN[a] + (idx[a] + 0.5) * cell;
        double margin;
        const int e = expected(c, 0.5 * cell, margin);
        const int s = L[i].state;
        if (s == 2 && level < maxLevel) borderBelow++;
        if (s < 0 || s > 2) { wrong++; continue; }
        #pragma omp atomic
        confusion[e][s]++;
        if (e != s) { if (margin > tol) wrong++; else doubtful++; }
    }
    for (int e = 0; e < 3; e++) for (int s = 0; s < 3; s++) byState[s] += confusion[e][s];

    // Cobertura: puntos al azar del interior del dominio deben caer en alguna
    // hoja (la poda no debe haber eliminado celdas que tocan el sólido).
    std::vector<uint64_t> keys(L.size());
    for (size_t i = 0; i < L.size(); i++) keys[i] = L[i].key;
    const long long samples = 2000000;
    long long insideSamples = 0, uncovered = 0;
    uint64_t seed = 12345;
    auto rnd = [&]() { seed = seed * 6364136223846793005ull + 1442695040888963407ull; return (seed >> 11) * (1.0 / 9007199254740992.0); };
    for (long long s = 0; s < samples; s++) {
        V3 p;
        for (int a = 0; a < 3; a++) p[a] = ROOT_MIN[a] + rnd() * ROOT_SIDE;
        double dout = -1e300, din = -1e300;
        for (size_t f = 0; f < outer.n.size(); f++) dout = std::max(dout, dot(outer.n[f], p) - outer.off[f]);
        if (shell) for (size_t f = 0; f < inner.n.size(); f++) din = std::max(din, dot(inner.n[f], p) - inner.off[f]);
        if (!(dout < -tol && (!shell || din > tol))) continue;
        insideSamples++;
        bool found = false;
        for (int l = 0; l <= maxLevel && !found; l++) {
            const double cell = ROOT_SIDE / (double)(1u << l);
            uint64_t q[3];
            for (int a = 0; a < 3; a++) q[a] = (uint64_t)std::floor((p[a] - ROOT_MIN[a]) / cell);
            found = std::binary_search(keys.begin(), keys.end(), makeKey(l, q[0], q[1], q[2]));
        }
        uncovered += !found;
    }

    printf("hojas=%zu nivel_max=%d fuera=%lld dentro=%lld borde=%lld\n", L.size(), maxLevel,
           byState[0], byState[1], byState[2]);
    printf("esperado/obtenido (filas fuera,dentro,borde): ");
    for (int e = 0; e < 3; e++) printf("%s%lld,%lld,%lld", e ? " | " : "", confusion[e][0], confusion[e][1], confusion[e][2]);
    printf("\nmal_clasificadas=%lld dudosas=%lld borde_bajo_nivel_max=%lld puntos_interiores=%lld sin_cubrir=%lld\n",
           wrong, doubtful, borderBelow, insideSamples, uncovered);
    return wrong || borderBelow || uncovered ? 2 : 0;
}

int main(int argc, char** argv) {
    if (argc == 4 && !strcmp(argv[1], "balance")) { loadRoot(argv[2]); return balance(argv[3]); }
    if (argc == 5 && !strcmp(argv[1], "comparar")) { loadRoot(argv[2]); return compare(argv[3], argv[4]); }
    if ((argc == 4 || argc == 5) && !strcmp(argv[1], "geometria")) {
        loadRoot(argv[2]);
        return geometry(argv[2], argv[3], argc == 5 ? atoll(argv[4]) : 0);
    }
    fprintf(stderr, "Uso: %s balance|comparar|geometria modelo.mdl a.vtk [b.vtk|n]\n", argv[0]);
    return 1;
}
