/* _newton_pools of method/structure.py, pool by pool, with numpy's own order of additions: same result to the last bit.
   Compile with -O2 -ffp-contract=off (no fused multiply-add, no reordering). */
#include <math.h>
#include <string.h>
/* numpy's add.reduce over a contiguous row (pairwise sum, n <= 128: eight running sums, then the rest) */
static double row_sum(const double *v, long n) {
    if (n < 8) { double r = -0.0; for (long i = 0; i < n; i++) r += v[i]; return r; }
    double r[8]; long i;
    for (i = 0; i < 8; i++) r[i] = v[i];
    for (i = 8; i < n - (n % 8); i += 8) for (int j = 0; j < 8; j++) r[j] += v[i + j];
    double s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; i++) s += v[i];
    return s;
}
static double nmax(double a, double b) { return (a >= b || isnan(a)) ? a : b; }
static double nmin(double a, double b) { return (a <= b || isnan(a)) ? a : b; }
int newton_pools(long N, long L, const double *cap, const double *slope, const double *gap, const double *budget, double *out) {
    double raw[128], on[128];
    if (L > 128) return 1;
    for (long p = 0; p < N; p++) {
        const double *c = cap + p * L, *k = slope + p * L, *g = gap + p * L; double *w = out + p * L, b = budget[p];
        double a = -g[0], z = (k[0] > 0 ? c[0] / k[0] : 0.0) - g[0];
        for (long s = 1; s < L; s++) { a = nmin(a, -g[s]); z = nmax(z, (k[s] > 0 ? c[s] / k[s] : 0.0) - g[s]); }
        double x = 0.5 * (a + z);
        for (int step = 0; step < 80; step++) {
            for (long s = 0; s < L; s++) {
                raw[s] = k[s] * (x + g[s]);
                w[s] = nmin(nmax(raw[s], 0.0), c[s]);
                on[s] = k[s] * ((raw[s] > 0 && raw[s] < c[s]) ? 1.0 : 0.0);
            }
            double miss = b - row_sum(w, L), rate = row_sum(on, L);
            if (fabs(miss) <= 1e-12 * (1.0 + b)) break;
            if (step == 79) break;
            if (miss > 0) a = x; else z = x;
            double newton = x + miss / nmax(rate, 1e-12);
            x = (rate > 0 && newton > a && newton < z) ? newton : 0.5 * (a + z);
        }
    }
    return 0;
}
/* The same for arrays stored column by column: numpy then adds each row's values one after another. Once some pools are solved and
   the others are copied out, `after` says how the copies are stored: 0 row by row (pairwise again), 1 still column by column. */
static double plain_sum(const double *v, long n) { double r = v[0]; for (long i = 1; i < n; i++) r += v[i]; return r; }
int newton_pools_columns(long N, long L, const double *cap, const double *slope, const double *gap, const double *budget, double *out,
                         double *a, double *z, double *x, char *solved, int after) {
    double raw[128], on[128]; int plain = 1;
    if (L > 128) return 1;
    for (long p = 0; p < N; p++) {
        const double *c = cap + p * L, *k = slope + p * L, *g = gap + p * L;
        a[p] = -g[0]; z[p] = (k[0] > 0 ? c[0] / k[0] : 0.0) - g[0]; solved[p] = 0;
        for (long s = 1; s < L; s++) { a[p] = nmin(a[p], -g[s]); z[p] = nmax(z[p], (k[s] > 0 ? c[s] / k[s] : 0.0) - g[s]); }
        x[p] = 0.5 * (a[p] + z[p]);
    }
    for (int step = 0; step < 80; step++) {
        int any = 0, open = 0;
        for (long p = 0; p < N; p++) {
            if (solved[p]) continue;
            const double *c = cap + p * L, *k = slope + p * L, *g = gap + p * L; double *w = out + p * L, b = budget[p];
            for (long s = 0; s < L; s++) {
                raw[s] = k[s] * (x[p] + g[s]);
                w[s] = nmin(nmax(raw[s], 0.0), c[s]);
                on[s] = k[s] * ((raw[s] > 0 && raw[s] < c[s]) ? 1.0 : 0.0);
            }
            double miss = b - (plain ? plain_sum(w, L) : row_sum(w, L)), rate = plain ? plain_sum(on, L) : row_sum(on, L);
            if (fabs(miss) <= 1e-12 * (1.0 + b) || step == 79) { solved[p] = 1; any = 1; continue; }
            open = 1;
            if (miss > 0) a[p] = x[p]; else z[p] = x[p];
            double newton = x[p] + miss / nmax(rate, 1e-12);
            x[p] = (rate > 0 && newton > a[p] && newton < z[p]) ? newton : 0.5 * (a[p] + z[p]);
        }
        if (!open) break;
        if (any && !after) plain = 0;
    }
    return 0;
}
