// LCS patterns for the certificate (docs/CERTIFY.md, C2). A one-layer windowed
// model's prediction for token t is a function of pattern(t) = (token t-1, type
// of token t, the earlier tokens at the 8 offsets of the 3x3 window around t).
// Collects every pattern of every instance with n, m <= KX (exhaustive), of
// random training-range instances (<= 16) and of random long ones; checks that
// each pattern has one label and which long-instance patterns short ones miss.
// Build and run: g++ -O2 -o patterns patterns.cpp && ./patterns [KX=8]
#include <bits/stdc++.h>
#include <cassert>
using namespace std;

struct Tok {
    int8_t ty, f[4];
    int r, c;
}; // ty: B 0, A 1, X 2, K 3 (lcs.py); fields 0..9, NUL = 10
const int8_t NUL = 10;
const bool Z = getenv("Z") != nullptr; // lcsz.py: column 0 of every counter row
                                       // is a given zero token (type 4)

vector<Tok> make(const vector<int> &a, const vector<int> &b,
                 int *lcs = nullptr) { // port of lcs.make
    int n = a.size(), m = b.size();
    vector<Tok> T;
    for (int j = 1; j <= m; j++)
        T.push_back({0, {NUL, (int8_t)b[j - 1], NUL, NUL}, 0, j});
    for (int i = 1; i <= n; i++)
        T.push_back({1, {(int8_t)a[i - 1], NUL, NUL, NUL}, i, 0});
    vector<int> dh(m + 1, 0);
    for (int i = 1; i <= n; i++) {
        int dv = 0;
        vector<int> row(m + 1, 0);
        for (int j = 1; j <= m; j++) {
            int x = dv, y = dh[j], z = max({x, y, int(a[i - 1] == b[j - 1])});
            row[j] = z - x, dv = z - y;
            T.push_back({2,
                         {(int8_t)a[i - 1], (int8_t)b[j - 1], (int8_t)(z - x),
                          (int8_t)(z - y)},
                         i,
                         j});
        }
        dh = row;
    }
    int K = 0, s = 0;
    while (m >> K)
        K++;
    vector<int> inc = dh;
    for (int k = 0; k < K; k++) {
        int d = 0;
        vector<int> carry(m + 1, 0);
        for (int j = 0; j <= m; j++) {
            int v = d + inc[j];
            d = v % 2, carry[j] = v / 2;
            T.push_back({int8_t(Z && j == 0 ? 4 : 3),
                         {NUL, NUL, (int8_t)d, (int8_t)(v / 2)},
                         n + 1 + k,
                         j});
            if (j == m)
                s += d << k;
        }
        inc = carry;
    }
    if (lcs)
        *lcs = s;
    return T;
}

int lcs_ref(const vector<int> &a, const vector<int> &b) {
    vector<vector<int>> L(a.size() + 1, vector<int>(b.size() + 1, 0));
    for (size_t i = 1; i <= a.size(); i++)
        for (size_t j = 1; j <= b.size(); j++)
            L[i][j] = max({L[i - 1][j], L[i][j - 1],
                           L[i - 1][j - 1] + int(a[i - 1] == b[j - 1])});
    return L[a.size()][b.size()];
}

void put(string &s, const Tok *t) {
    s += t ? char(t->ty) : char(-1);
    for (int k = 0; k < 4; k++)
        s += t ? char(t->f[k]) : char(-1);
}

struct Set { // pattern -> label (the target's fields); conflicts = a pattern
             // seen with two labels
    unordered_map<string, string> m;
    long conflicts = 0, tokens = 0;
    long
    missing_from(const Set &o) const { // distinct patterns here that o lacks
        long d = 0;
        for (auto &[p, l] : m)
            d += !o.m.count(p);
        return d;
    }
};

void add(Set &S, const vector<Tok> &T, Set *ref = nullptr,
         long *unseen = nullptr) {
    int R = 0, C = 0;
    for (auto &t : T)
        R = max(R, t.r), C = max(C, t.c);
    vector<int> at((R + 3) * (C + 3), -1);
    auto cell = [&](int r, int c) {
        return (r < 0 || c < 0 || r > R || c > C) ? -1 : at[r * (C + 3) + c];
    };
    for (int k = 0; k < (int)T.size(); k++)
        at[T[k].r * (C + 3) + T[k].c] = k;
    for (int k = 0; k < (int)T.size(); k++) {
        if (T[k].ty < 2 || T[k].ty == 4)
            continue; // prompt tokens are given
        string p, l;
        put(p, &T[k - 1]);
        p += char(T[k].ty);
        for (int dr = -1; dr <= 1; dr++)
            for (int dc = -1; dc <= 1; dc++) {
                if (!dr && !dc)
                    continue;
                int u = cell(T[k].r + dr, T[k].c + dc);
                put(p, u >= 0 && u < k ? &T[u] : nullptr);
            }
        put(l, &T[k]);
        auto [it, fresh] = S.m.emplace(p, l);
        S.conflicts += !fresh && it->second != l, S.tokens++;
        if (ref && unseen)
            *unseen += !ref->m.count(p);
    }
}

vector<int> bits(long x, int n) {
    vector<int> v(n);
    for (int i = 0; i < n; i++)
        v[i] = x >> i & 1;
    return v;
}

// C2b, a sound superset of the reachable patterns. Every target of every
// instance appears, with the same pattern, in a region: at most 3x3 X cells
// (kind a: with the B row, A column and first counter row when those sides are
// real edges) or at most 3 counter rows (kind b), each side a real edge or a
// cut. Values flowing in across a cut are free (dh from above, dv from the
// left, counter digits from the left, counter increments from above); a target
// with an earlier neighbour beyond a cut is skipped; a previous token outside
// the region takes every value of its type.
void regions(Set &F) {
    auto opts =
        [](int ty,
           int a =
               -1) { // every possible content of a type (an X cell's a digit
                     // fixed when known; dh = dv = 1 only when a == b)
            vector<Tok> o;
            if (ty == 1)
                for (int a = 0; a < 2; a++)
                    o.push_back({1, {(int8_t)a, NUL, NUL, NUL}, 0, 0});
            if (ty == 2)
                for (int x = 0; x < 16; x++)
                    if ((a < 0 || (x & 1) == a) &&
                        !((x & 1) != (x >> 1 & 1) && x >> 2 == 3))
                        o.push_back({2,
                                     {int8_t(x & 1), int8_t(x >> 1 & 1),
                                      int8_t(x >> 2 & 1), int8_t(x >> 3)},
                                     0,
                                     0});
            if (ty == 3)
                for (int x = 0; x < 3; x++)
                    o.push_back({3,
                                 {NUL, NUL, int8_t(x & 1), int8_t(x >> 1)},
                                 0,
                                 0}); // v = d + inc <= 2
            return o;
        };
    for (int kind = 0; kind < 2; kind++)
        for (int sides = 0; sides < 16; sides++) {
            bool L = sides & 1, Tp = (sides & 2) && !kind, Rt = sides & 4,
                 Bt = (sides & 8) && !kind; // real edges
            if (kind && (sides & 10))
                continue; // counter regions: top and bottom are cuts
            for (int R = 1; R <= 3; R++)
                for (int C = 1; C <= 3; C++) {
                    int c0 = L ? 0 : 1, nf = kind
                                                 ? (C + 1 - c0) + (L ? 0 : R)
                                                 : R + C + (Tp ? 0 : C) +
                                                       (L ? 0 : R) + (Bt && !L);
                    for (long mask = 0; mask < (1L << nf); mask++) {
                        int q = 0;
                        auto bit = [&]() { return int(mask >> q++ & 1); };
                        vector<Tok> T;
                        int r1 = R;
                        if (!kind) {
                            vector<int> a(R + 1), b(C + 1), dh(C + 1, 0);
                            for (int i = 1; i <= R; i++)
                                a[i] = bit();
                            for (int j = 1; j <= C; j++)
                                b[j] = bit();
                            if (!Tp)
                                for (int j = 1; j <= C; j++)
                                    dh[j] = bit();
                            if (Tp)
                                for (int j = 1; j <= C; j++)
                                    T.push_back({0,
                                                 {NUL, (int8_t)b[j], NUL, NUL},
                                                 0,
                                                 j});
                            if (L)
                                for (int i = 1; i <= R; i++)
                                    T.push_back({1,
                                                 {(int8_t)a[i], NUL, NUL, NUL},
                                                 i,
                                                 0});
                            for (int i = 1; i <= R; i++) {
                                int dv = L ? 0 : bit();
                                vector<int> row(C + 1, 0);
                                for (int j = 1; j <= C; j++) {
                                    int x = dv, y = dh[j],
                                        z = max({x, y, int(a[i] == b[j])});
                                    row[j] = z - x, dv = z - y;
                                    T.push_back(
                                        {2,
                                         {(int8_t)a[i], (int8_t)b[j],
                                          (int8_t)(z - x), (int8_t)(z - y)},
                                         i,
                                         j});
                                }
                                dh = row;
                            }
                            if (Bt) { // the first counter row; increments dh(n,
                                      // j), none in column 0
                                int d = L ? 0 : bit();
                                for (int j = c0; j <= C; j++) {
                                    int v = d + (j ? dh[j] : 0);
                                    d = v % 2;
                                    T.push_back({int8_t(Z && j == 0 ? 4 : 3),
                                                 {NUL, NUL, (int8_t)(v % 2),
                                                  (int8_t)(v / 2)},
                                                 R + 1,
                                                 j});
                                }
                                r1 = R + 1;
                            }
                        } else { // counter rows 1..R below a cut: free
                                 // increments into the first, free digits from
                                 // the left
                            vector<int> inc(C + 1, 0);
                            for (int j = c0; j <= C; j++)
                                inc[j] = bit();
                            for (int i = 1; i <= R; i++) {
                                int d = L ? 0 : bit();
                                vector<int> carry(C + 1, 0);
                                for (int j = c0; j <= C; j++) {
                                    int v = d + inc[j];
                                    d = v % 2, carry[j] = v / 2;
                                    T.push_back({int8_t(Z && j == 0 ? 4 : 3),
                                                 {NUL, NUL, (int8_t)(v % 2),
                                                  (int8_t)(v / 2)},
                                                 i,
                                                 j});
                                }
                                inc = carry;
                            }
                        }
                        int r0 = (!kind && Tp) ? 0 : 1;
                        map<pair<int, int>, int> at;
                        for (int k = 0; k < (int)T.size(); k++)
                            at[{T[k].r, T[k].c}] = k;
                        auto tok = [&](int r, int c) {
                            auto it = at.find({r, c});
                            return it == at.end() ? -1 : it->second;
                        };
                        for (int k = 0; k < (int)T.size(); k++) {
                            const Tok &t = T[k];
                            if (t.ty < 2 || t.ty == 4)
                                continue;
                            string p;
                            bool skip = false;
                            for (int dr = -1; dr <= 1 && !skip; dr++)
                                for (int dc = -1; dc <= 1 && !skip; dc++) {
                                    if (!dr && !dc)
                                        continue;
                                    int nr = t.r + dr, nc = t.c + dc;
                                    if (nr >= r0 && nr <= r1 && nc >= c0 &&
                                        nc <= C) {
                                        int u = tok(nr, nc);
                                        put(p,
                                            u >= 0 && u < k ? &T[u] : nullptr);
                                    } else if ((nc < c0 && L) ||
                                               (nr < r0 && Tp) ||
                                               (nc > C && Rt)) {
                                        put(p, nullptr); // beyond a real edge:
                                                         // no token
                                    } else { // beyond a cut: an earlier token
                                             // there would be unknown
                                        bool earlier =
                                            nr < t.r ||
                                            (nr == t.r && nc < t.c) ||
                                            (!kind && nr > t.r && nc == 0 &&
                                             L && t.ty == 2);
                                        if (earlier)
                                            skip = true;
                                        else
                                            put(p, nullptr);
                                    }
                                }
                            if (skip)
                                continue;
                            vector<Tok>
                                prev; // the real previous token: in the region,
                                      // or every value of its type
                            bool start =
                                L && t.c == (t.ty == 2 ? 1 : 0) &&
                                !(Z &&
                                  t.ty == 3); // with Z a counter row's first
                                              // target has Z before it
                            if (!start)
                                prev = {T[tok(t.r, t.c - 1)]};
                            else if (t.ty == 2 && Tp && t.r == 1)
                                prev = Bt ? vector<Tok>{T[tok(R, 0)]} : opts(1);
                            else if (t.ty == 2)
                                prev = Rt ? vector<Tok>{T[tok(t.r - 1, C)]}
                                          : opts(2, T[tok(t.r - 1, 1)].f[0]);
                            else if (!kind)
                                prev = Rt ? vector<Tok>{T[tok(R, C)]}
                                          : opts(2, T[tok(R, 1)].f[0]);
                            else
                                prev = Rt ? vector<Tok>{T[tok(t.r - 1, C)]}
                                          : opts(3);
                            string l;
                            put(l, &t);
                            for (auto &pv : prev) {
                                string full;
                                put(full, &pv);
                                full += char(t.ty);
                                full += p;
                                auto [it, fresh] = F.m.emplace(full, l);
                                F.conflicts += !fresh && it->second != l,
                                    F.tokens++;
                            }
                        }
                    }
                }
        }
}

int main(int argc, char **argv) {
    int KX = argc > 1 ? atoi(argv[1]) : 8;
    mt19937_64 rng(0);
    auto rnd = [&](int n) {
        vector<int> v(n);
        for (auto &x : v)
            x = rng() & 1;
        return v;
    };
    for (int it = 0; it < 2000; it++) { // the port computes LCS
        auto a = rnd(1 + rng() % 40), b = rnd(1 + rng() % 40);
        int s;
        make(a, b, &s);
        assert(s == lcs_ref(a, b));
    }
    Set ex; // exhaustive: every pair of binary strings with lengths <= k, for k
            // = 1..KX
    for (int k = 1; k <= KX; k++) {
        for (int n = 1; n <= k; n++)
            for (int m = 1; m <= k; m++) {
                if (max(n, m) != k)
                    continue;
                for (long x = 0; x < (1L << n); x++)
                    for (long y = 0; y < (1L << m); y++)
                        add(ex, make(bits(x, n), bits(y, m)));
            }
        printf(
            "exhaustive n, m <= %2d: %7zu distinct patterns, %ld conflicts\n",
            k, ex.m.size(), ex.conflicts);
    }
    Set tr; // the training distribution: n, m uniform in 1..16
    for (int it = 0; it < 200000; it++)
        add(tr, make(rnd(1 + rng() % 16), rnd(1 + rng() % 16)));
    printf("random training range (200k instances, %ld tokens): %zu distinct, "
           "%ld conflicts, %ld not in exhaustive\n",
           tr.tokens, tr.m.size(), tr.conflicts, tr.missing_from(ex));
    Set fr;
    regions(fr);
    printf("free-boundary regions: %zu distinct, %ld conflicts; %ld not in "
           "exhaustive, %ld exhaustive not in it\n",
           fr.m.size(), fr.conflicts, fr.missing_from(ex), ex.missing_from(fr));
    { // the set to certify on (C4): 46 pattern bytes, 5 label bytes, 1 byte =
      // also seen in a real instance; -1 = absent
        FILE *o = fopen(
            Z ? "results/lcsz_patterns.bin" : "results/lcs_patterns.bin", "wb");
        for (auto &[p, l] : fr.m) {
            fwrite(p.data(), 1, 46, o);
            fwrite(l.data(), 1, 5, o);
            fputc(ex.m.count(p) > 0, o);
        }
        fclose(o);
    }
    if (getenv("DIAG")) { // where the region-only patterns come from: target
                          // type, previous token's type, neighbours present
        map<string, int> why;
        for (auto &[p, l] : fr.m)
            if (!ex.m.count(p)) {
                string k = "target " + to_string(p[5]) + " prev " +
                           to_string(p[0]) + " nbrs ";
                for (int o = 0; o < 8; o++)
                    k += p[6 + 5 * o] == char(-1) ? '.'
                                                  : char('0' + p[6 + 5 * o]);
                why[k]++;
            }
        for (auto &[k, c] : why)
            printf("  %5d  %s\n", c, k.c_str());
    }
    for (int n : {32, 64, 128, 256, 512}) {
        Set te;
        long ue = 0, ut = 0;
        for (int it = 0; it < (n <= 128 ? 20 : 4); it++) {
            auto T = make(rnd(n), rnd(n));
            add(te, T, &ex, &ue);
            add(te, T, &tr, &ut);
        }
        printf("n = m = %3d: %8ld tokens, %6zu distinct, conflicts %ld; "
               "occurrences unseen in exhaustive %ld, in training %ld\n",
               n, te.tokens / 2, te.m.size(), te.conflicts, ue, ut);
    }
}
