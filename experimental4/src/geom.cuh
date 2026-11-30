// ---------------------------------------------------------------------------
// Geometría en doble precisión portada de MixedOcTree para reproducir
// exactamente sus decisiones (intersección triángulo-octante y dentro/fuera).
//
// Funciones derivadas de Mix-mesher, Copyright (C) 2013-2017 Claudio Lobos,
// distribuido bajo GNU GPL v3 o posterior (external/MixedOcTree):
//   Visitors/IntersectionsVisitor.cpp, SurfTriangle.cpp, TriMesh.cpp
//
// El orden de las operaciones se conserva a propósito: cambiarlo altera el
// redondeo y puede cambiar la decisión en casos tangentes.
// ---------------------------------------------------------------------------
#ifndef GEOM_CUH
#define GEOM_CUH

#include <cuda_runtime.h>
#include <math.h>

#define HD __host__ __device__

struct V3 { double x, y, z; };

HD inline V3 v3(double x, double y, double z) { V3 r = {x, y, z}; return r; }
HD inline V3 operator-(const V3& a, const V3& b) { return v3(a.x - b.x, a.y - b.y, a.z - b.z); }
HD inline V3 operator+(const V3& a, const V3& b) { return v3(a.x + b.x, a.y + b.y, a.z + b.z); }
HD inline V3 scale(const V3& a, double s) { return v3(a.x * s, a.y * s, a.z * s); }
HD inline double dot(const V3& a, const V3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
HD inline V3 cross(const V3& a, const V3& b) {
    return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
HD inline double norm(const V3& a) { return sqrt(a.x * a.x + a.y * a.y + a.z * a.z); }

// Vista de la malla (válida en host o en device según los punteros).
struct MeshView {
    const V3*   v;    // vértices
    const int3* t;    // triángulos
    const V3*   tn;   // normal (sin normalizar) por triángulo
    const V3*   vn;   // pseudo-normal por vértice
    const V3*   en;   // pseudo-normal por arista: 3 por triángulo (ab, bc, ac)
    int         ntris;
};

// --------------------------------------------------------------------------
// Intersección triángulo - caja (IntersectionsVisitor::intersectsTriangle).
// --------------------------------------------------------------------------
HD inline unsigned computePosition(const V3& p, const V3& lo, const V3& hi) {
    unsigned sides = 0;
    if (p.x < lo.x) sides += 1;  else if (hi.x < p.x) sides += 2;
    if (p.y < lo.y) sides += 4;  else if (hi.y < p.y) sides += 8;
    if (p.z < lo.z) sides += 16; else if (hi.z < p.z) sides += 32;
    return sides;
}

HD inline bool clipGeneralCase(const V3& p1, const V3& p2, const V3& lo, const V3& hi) {
    const double dx = p2.x - p1.x, dy = p2.y - p1.y, dz = p2.z - p1.z;
    double X, Y, Z, t;

    t = (lo.x - p1.x) / dx;
    if (0 <= t && t <= 1) {
        Y = p1.y + t * dy;
        if (lo.y <= Y && Y <= hi.y) { Z = p1.z + t * dz; if (lo.z <= Z && Z <= hi.z) return true; }
    }
    t = (hi.x - p1.x) / dx;
    if (0 <= t && t <= 1) {
        Y = p1.y + t * dy;
        if (lo.y <= Y && Y <= hi.y) { Z = p1.z + t * dz; if (lo.z <= Z && Z <= hi.z) return true; }
    }
    t = (lo.y - p1.y) / dy;
    if (0 <= t && t <= 1) {
        X = p1.x + t * dx;
        if (lo.x <= X && X <= hi.x) { Z = p1.z + t * dz; if (lo.z <= Z && Z <= hi.z) return true; }
    }
    t = (hi.y - p1.y) / dy;
    if (0 <= t && t <= 1) {
        X = p1.x + t * dx;
        if (lo.x <= X && X <= hi.x) { Z = p1.z + t * dz; if (lo.z <= Z && Z <= hi.z) return true; }
    }
    t = (lo.z - p1.z) / dz;
    if (0 <= t && t <= 1) {
        X = p1.x + t * dx;
        if (lo.x <= X && X <= hi.x) { Y = p1.y + t * dy; if (lo.y <= Y && Y <= hi.y) return true; }
    }
    t = (hi.z - p1.z) / dz;
    if (0 <= t && t <= 1) {
        X = p1.x + t * dx;
        if (lo.x <= X && X <= hi.x) { Y = p1.y + t * dy; if (lo.y <= Y && Y <= hi.y) return true; }
    }
    return false;
}

// SurfTriangle::segmentIntersection
HD inline bool segmentIntersection(const V3& p0, const V3& p1, const V3& p2, const V3& n,
                                   const V3& e1, const V3& e2) {
    const double dis_min = dot(e1 - p0, n);
    const double dis_max = dot(e2 - p0, n);
    if ((dis_max > 0 && dis_min > 0) || (dis_max < 0 && dis_min < 0)) return false;

    const double s = dis_min / (dis_min - dis_max);
    const V3 q = e1 + scale(e2 - e1, s);
    const V3 u = p1 - p0, v = p2 - p0, w = q - p0;
    const double uu = dot(u, u), vv = dot(v, v), uv = dot(u, v);
    const double wv = dot(w, v), wu = dot(w, u);
    const double d = uv * uv - uu * vv;
    if (d == 0) return false;
    const double si = (uv * wv - vv * wu) / d;
    const double ti = (uv * wu - uu * wv) / d;
    return si >= 0 && ti >= 0 && (si + ti) <= 1;
}

HD inline bool intersectsTriangle(const MeshView& m, int f, const V3& lo, const V3& hi) {
    const int3 tri = m.t[f];
    const V3 p[3] = {m.v[tri.x], m.v[tri.y], m.v[tri.z]};
    unsigned sides[3];
    for (int i = 0; i < 3; i++) {
        sides[i] = computePosition(p[i], lo, hi);
        if (sides[i] == 0) return true;
    }
    if ((sides[0] & sides[1] & sides[2]) != 0) return false;

    for (int i = 0; i < 3; i++) {
        const unsigned r = sides[i] | sides[(i + 1) % 3];
        if (r == 48 || r == 12 || r == 3) return true;
    }
    for (int i = 0; i < 3; i++)
        if (clipGeneralCase(p[i], p[(i + 1) % 3], lo, hi)) return true;

    // Las 12 aristas de la caja contra el triángulo.
    const V3 c[8] = {v3(lo.x, lo.y, lo.z), v3(lo.x, lo.y, hi.z), v3(hi.x, lo.y, hi.z),
                     v3(hi.x, lo.y, lo.z), v3(lo.x, hi.y, lo.z), v3(lo.x, hi.y, hi.z),
                     v3(hi.x, hi.y, hi.z), v3(hi.x, hi.y, lo.z)};
    const int ed[12][2] = {{0,1},{1,2},{2,3},{3,0},{0,4},{1,5},{2,6},{3,7},{4,5},{5,6},{6,7},{7,4}};
    const V3 n = m.tn[f];
    for (int i = 0; i < 12; i++)
        if (segmentIntersection(p[0], p[1], p[2], n, c[ed[i][0]], c[ed[i][1]])) return true;
    return false;
}

// --------------------------------------------------------------------------
// TriMesh::SignedDistToTriangle. Devuelve la bandera "coplanar".
// --------------------------------------------------------------------------
HD inline bool signedDistToTriangle(const MeshView& m, const V3& pP, int iT,
                                    double& pDist, bool& pIsIn) {
    const int3 tri = m.t[iT];
    const V3 pA = m.v[tri.x], pB = m.v[tri.y], pC = m.v[tri.z];

    const V3 AB = pB - pA, AC = pC - pA, BC = pC - pB;
    const V3 N = cross(AB, AC);
    const double N2 = dot(N, N);

    bool coplanar = false;
    const V3 AP = pP - pA;
    const double k = dot(AP, N) / N2;
    if (fabs(k) < 1E-8) coplanar = true;

    const V3 P1 = pP - scale(N, k);
    const V3 AP1 = P1 - pA;
    {
        const double x = dot(cross(AP1, AC), N) / N2;
        const double y = dot(cross(AB, AP1), N) / N2;
        if (x >= 0 && y >= 0 && x + y <= 1) {
            const double lAbsDist = norm(pP - P1);
            const double lSgn = dot(N, pP - P1);
            pDist = lSgn < 0 ? -lAbsDist : lAbsDist;
            pIsIn = lSgn < 0;
            return false;
        }
    }

    V3 proj, projN;
    {   // arista AB
        const double t = dot(AP1, AB) / dot(AB, AB);
        if (t < 0)      { proj = pA; projN = m.vn[tri.x]; }
        else if (t > 1) { proj = pB; projN = m.vn[tri.y]; }
        else            { proj = pA + scale(AB, t); projN = m.en[iT * 3]; }
        pDist = norm(proj - pP);
    }
    {   // arista AC
        const double t = dot(AP1, AC) / dot(AC, AC);
        V3 P2, P2N;
        if (t < 0)      { P2 = pA; P2N = m.vn[tri.x]; }
        else if (t > 1) { P2 = pC; P2N = m.vn[tri.z]; }
        else            { P2 = pA + scale(AC, t); P2N = m.en[iT * 3 + 2]; }
        const double d = norm(P2 - pP);
        if (d < pDist) { pDist = d; proj = P2; projN = P2N; }
    }
    {   // arista BC
        const double t = dot(P1 - pB, BC) / dot(BC, BC);
        V3 P2, P2N;
        if (t < 0)      { P2 = pB; P2N = m.vn[tri.y]; }
        else if (t > 1) { P2 = pC; P2N = m.vn[tri.z]; }
        else            { P2 = pB + scale(BC, t); P2N = m.en[iT * 3 + 1]; }
        const double d = norm(P2 - pP);
        if (d < pDist) { pDist = d; proj = P2; projN = P2N; }
    }

    if (dot(projN, pP - proj) < 0) pDist = -pDist;
    pIsIn = pDist < 1E-8;
    return coplanar;
}

// TriMesh::pointIsInMesh(p): contra toda la malla.
HD inline bool pointIsInMeshAll(const MeshView& m, const V3& p) {
    double closest = HUGE_VAL;
    bool in = false;
    for (int f = 0; f < m.ntris; f++) {
        double d = 0; bool isIn = false;
        signedDistToTriangle(m, p, f, d, isIn);
        d = fabs(d);
        if (d < closest) { closest = d; in = isIn; }
    }
    return in;
}

// TriMesh::pointIsInMesh(p, caras): solo contra la lista de caras dada.
HD inline bool pointIsInMeshList(const MeshView& m, const V3& p, const int* faces, int n) {
    double closest = HUGE_VAL;
    bool in = false, one_good = false;
    for (int i = 0; i < n; i++) {
        double d = 0; bool isIn = false;
        const bool coplanar = signedDistToTriangle(m, p, faces[i], d, isIn);
        d = fabs(d);
        if (coplanar) {
            if (!one_good && d < closest) { closest = d; in = isIn; }
        } else {
            if (!one_good || d < closest) { closest = d; in = isIn; }
            one_good = true;
        }
    }
    return in;
}

// Mesher::isItIn: hijo que no corta ninguna cara del padre.
HD inline bool isItIn(const MeshView& m, const int* faces, int n, const V3& lo, const V3& hi) {
    const bool first  = pointIsInMeshList(m, lo, faces, n);
    const bool second = pointIsInMeshList(m, hi, faces, n);
    if (first == second) return first;
    return pointIsInMeshAll(m, lo);
}

#endif // GEOM_CUH
