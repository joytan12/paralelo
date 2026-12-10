// Verificación exacta de mallas Octree exportadas en VTK Legacy (ASCII o BINARY).
//
//   verificar_vtk balance  modelo.mdl a.vtk          2:1 (cara, arista, vértice) y solapes
//   verificar_vtk comparar modelo.mdl a.vtk b.vtk    igualdad hoja por hoja
//
// Cada hoja se convierte a (nivel, i, j, k) enteros respecto del cubo raíz, de
// modo que la vecindad no depende de ninguna tolerancia de punto flotante.
// Código de salida: 0 = cumple / idénticas, 2 = no, 1 = error.
#include <algorithm>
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

int main(int argc, char** argv) {
    if (argc == 4 && !strcmp(argv[1], "balance")) { loadRoot(argv[2]); return balance(argv[3]); }
    if (argc == 5 && !strcmp(argv[1], "comparar")) { loadRoot(argv[2]); return compare(argv[3], argv[4]); }
    fprintf(stderr, "Uso: %s balance|comparar modelo.mdl a.vtk [b.vtk]\n", argv[0]);
    return 1;
}
