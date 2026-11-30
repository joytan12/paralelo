// Compara dos archivos .oct hoja por hoja: caja, nivel y lista de triángulos.
// Uso: compare_oct referencia.oct nuestro.oct
// Salida: 0 si son idénticos, 2 si difieren, 1 si hay un error de lectura.
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <vector>

struct Octant {
    std::array<double, 6> box;   // xmin ymin zmin xmax ymax zmax
    int level;
    std::vector<unsigned> faces;
};
typedef std::pair<std::array<double, 6>, int> Key;

static bool readOct(const char* path, std::map<Key, std::vector<unsigned>>& out) {
    FILE* f = fopen(path, "r");
    if (!f) { fprintf(stderr, "No se pudo abrir %s\n", path); return false; }
    auto fail = [&]() { fprintf(stderr, "%s: formato inválido\n", path); fclose(f); return false; };

    size_t np, ne, no;
    if (fscanf(f, "%zu %zu %zu", &np, &ne, &no) != 3) return fail();
    std::vector<double> p(np * 3);
    for (double& c : p)
        if (fscanf(f, "%lf", &c) != 1) return fail();
    for (size_t i = 0; i < ne * 3; i++) {
        unsigned skip;
        if (fscanf(f, "%u", &skip) != 1) return fail();
    }
    size_t duplicated = 0;
    for (size_t i = 0; i < no; i++) {
        unsigned n, level, nf;
        if (fscanf(f, "%u", &n) != 1 || n != 8) return fail();
        std::array<double, 6> box = {1e300, 1e300, 1e300, -1e300, -1e300, -1e300};
        for (unsigned j = 0; j < 8; j++) {
            size_t id;
            if (fscanf(f, "%zu", &id) != 1 || id >= np) return fail();
            for (int a = 0; a < 3; a++) {
                box[a] = std::min(box[a], p[id * 3 + a]);
                box[a + 3] = std::max(box[a + 3], p[id * 3 + a]);
            }
        }
        if (fscanf(f, "%u %u", &level, &nf) != 2) return fail();
        std::vector<unsigned> faces(nf);
        for (unsigned& face : faces)
            if (fscanf(f, "%u", &face) != 1) return fail();
        std::sort(faces.begin(), faces.end());
        if (!out.emplace(Key(box, (int)level), faces).second) duplicated++;
    }
    fclose(f);
    if (duplicated) fprintf(stderr, "%s: %zu octantes repetidos\n", path, duplicated);
    return duplicated == 0;
}

int main(int argc, char** argv) {
    if (argc != 3) { fprintf(stderr, "Uso: %s referencia.oct nuestro.oct\n", argv[0]); return 1; }
    std::map<Key, std::vector<unsigned>> ref, ours;
    if (!readOct(argv[1], ref) || !readOct(argv[2], ours)) return 1;

    size_t same = 0, other_faces = 0, only_ref = 0;
    std::map<int, std::array<size_t, 3>> levels;   // nivel -> (ref, nuestro, idénticos)
    for (const auto& kv : ours) levels[kv.first.second][1]++;
    for (const auto& kv : ref) {
        levels[kv.first.second][0]++;
        const auto it = ours.find(kv.first);
        if (it == ours.end()) only_ref++;
        else if (it->second != kv.second) other_faces++;
        else { same++; levels[kv.first.second][2]++; }
    }
    const size_t only_ours = ours.size() - same - other_faces;

    printf("  Nivel  Referencia     Nuestro   Idénticas\n");
    for (const auto& kv : levels)
        printf("  %5d  %10zu  %10zu  %10zu\n", kv.first, kv.second[0], kv.second[1], kv.second[2]);
    printf("  Hojas idénticas (caja, nivel y triángulos): %zu\n", same);
    printf("  Solo en la referencia: %zu | Solo en la nuestra: %zu | Distintos triángulos: %zu\n",
           only_ref, only_ours, other_faces);

    const bool equal = only_ref == 0 && only_ours == 0 && other_faces == 0;
    printf("  %s\n", equal ? "RESULTADO: mallas IDÉNTICAS" : "RESULTADO: las mallas DIFIEREN");
    return equal ? 0 : 2;
}
