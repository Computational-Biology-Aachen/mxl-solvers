/* cvodes_wrapper.c: run_cvode and run_cvode_sens.
 *   - Decay x' = -k x: the sensitivities to k (-t x0 e^(-k t)) and to x0 (e^(-k t)) against
 *     their closed forms, for BDF and Adams, staggered and simultaneous, on a grid.
 *   - Robertson (stiff), sensitivities to its three rate constants, against the augmented
 *     system of 12 equations solved by run_cvode at rtol 1e-12.
 *   - Recording without a grid (every step, rows [y, S]), bad input, a failing sensitivity RHS.
 * Errors: max over t and components of |dS| / (|S| + atol / rtol), the error control's own
 * scale; the reference is exact (decay) or 1e-12 accurate (Robertson). */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cvodes_wrapper.h"
#include "interrupt.h"

static int failures;
static void check(const char *name, int ok, double err, double limit) {
    ok = ok && err <= limit;
    printf("%-58s %s  (err %.2e, limit %.0e)\n", name, ok ? "ok  " : "FAIL", err, limit);
    if (!ok) failures++;
}

/* ------------------------------------------------------------------ */
/* Decay, theta = (k, x0)                                              */
/* ------------------------------------------------------------------ */
static void decay(int n, double t, double *y, double *dy, double *p) {
    (void)n; (void)t;
    dy[0] = -p[0] * y[0];
}
/* [x, S_k, S_x0]: S_k' = -k S_k - x, S_x0' = -k S_x0 */
static void decay_aug(int n, double t, double *y, double *dy, double *p) {
    (void)n; (void)t;
    dy[0] = -p[0] * y[0];
    dy[1] = -p[0] * y[1] - y[0];
    dy[2] = -p[0] * y[2];
}

static void test_decay(void) {
    double k = 0.7, x0 = 2.0, pars[1] = {k}, grid[11];
    for (int i = 0; i <= 10; i++) grid[i] = 0.5 * i;
    const double rtol = 1e-8, atol = 1e-10;
    for (int adams = 0; adams < 2; adams++) {
        for (int ism = CVS_SIMULTANEOUS; ism <= CVS_STAGGERED; ism++) {
            double y[3] = {x0, 0.0, 1.0}, stats[CVS_N_STATS];
            init_output(16, 3);
            set_output_grid(grid, 11);
            int rc = run_cvode_sens(1, 2, decay, NULL, decay_aug, ism, adams, 0.0, 5.0, y, pars, rtol, atol, 0.0, 0,
                                    stats);
            double err = 0.0;
            int n_out = get_out_n();
            for (int i = 0; i < n_out; i++) {
                double t = get_out_t()[i], *row = get_out_y() + 3 * i, e = exp(-k * t);
                double ref[3] = {x0 * e, -t * x0 * e, e};
                for (int c = 0; c < 3; c++) {
                    double d = fabs(row[c] - ref[c]) / (fabs(ref[c]) + atol / rtol);
                    if (d > err) err = d;
                }
            }
            double e5 = exp(-k * 5.0);
            int final = fabs(y[1] + 5.0 * x0 * e5) <= 1e-6 && fabs(y[2] - e5) <= 1e-6;
            char name[96];
            snprintf(name, sizeof name, "decay, %s, %s: S vs closed form", adams ? "adams" : "bdf",
                     ism == CVS_SIMULTANEOUS ? "simultaneous" : "staggered");
            check(name, rc == 1 && n_out == 11 && final && stats[2] > 0, err, 100 * rtol);
            free_output();
        }
    }
}

/* ------------------------------------------------------------------ */
/* Robertson, theta = (p0, p1, p2)                                     */
/* ------------------------------------------------------------------ */
static void rober(int n, double t, double *y, double *dy, double *p) {
    (void)n; (void)t;
    dy[0] = -p[0] * y[0] + p[1] * y[1] * y[2];
    dy[1] = p[0] * y[0] - p[1] * y[1] * y[2] - p[2] * y[1] * y[1];
    dy[2] = p[2] * y[1] * y[1];
}
static void rober_aug(int n, double t, double *y, double *dy, double *p) {
    (void)n;
    rober(3, t, y, dy, p);
    const double J[3][3] = {{-p[0], p[1] * y[2], p[1] * y[1]},
                            {p[0], -p[1] * y[2] - 2 * p[2] * y[1], -p[1] * y[1]},
                            {0.0, 2 * p[2] * y[1], 0.0}};
    const double dfdp[3][3] = {{-y[0], y[1] * y[2], 0.0}, {y[0], -y[1] * y[2], -y[1] * y[1]}, {0.0, 0.0, y[1] * y[1]}};
    for (int j = 0; j < 3; j++) {
        const double *s = y + 3 * (1 + j);
        for (int i = 0; i < 3; i++) dy[3 * (1 + j) + i] = J[i][0] * s[0] + J[i][1] * s[1] + J[i][2] * s[2] + dfdp[i][j];
    }
}
/* rober_aug as the states' RHS of a plain solve of all 12 equations */
static void rober_full(int n, double t, double *y, double *dy, double *p) { rober_aug(n, t, y, dy, p); }

static void test_robertson(void) {
    double pars[3] = {0.04, 1e4, 3e7}, grid[8] = {0.0, 0.4, 4.0, 40.0, 400.0, 4e3, 4e4, 4e5};
    const int n_grid = 8;
    /* the reference: the augmented system at rtol 1e-12 */
    double ref[12] = {1, 0, 0}, refout[8 * 12];
    set_model_fn_ptr(rober_full);
    init_output(16, 12);
    set_output_grid(grid, n_grid);
    int rc_ref = run_cvode(12, 0.0, 4e5, ref, pars, 1e-12, 1e-20, 0.0, 0, 0);
    memcpy(refout, get_out_y(), sizeof refout);
    free_output();
    const double rtol = 1e-8, atol = 1e-14;
    for (int ism = CVS_SIMULTANEOUS; ism <= CVS_STAGGERED; ism++) {
        double y[12] = {1, 0, 0}, stats[CVS_N_STATS];
        init_output(16, 12);
        set_output_grid(grid, n_grid);
        int rc = run_cvode_sens(3, 3, rober, NULL, rober_aug, ism, 0, 0.0, 4e5, y, pars, rtol, atol, 0.0, 0, stats);
        double err = 0.0;
        /* scale per sensitivity column: |S| + atol / rtol with atol relative to the
         * sensitivity's own magnitude (they span 1e-12 .. 1e2), as errconS weights them */
        for (int i = 0; rc == 1 && i < n_grid; i++) {
            for (int c = 3; c < 12; c++) {
                double r = refout[12 * i + c], g = get_out_y()[12 * i + c];
                double d = fabs(g - r) / (fabs(r) + atol / rtol);
                if (d > err) err = d;
            }
        }
        char name[96];
        snprintf(name, sizeof name, "robertson, bdf, %s: S vs augmented rtol 1e-12",
                 ism == CVS_SIMULTANEOUS ? "simultaneous" : "staggered");
        check(name, rc_ref == 1 && rc == 1 && get_out_n() == n_grid, err, 1e-5);
        free_output();
    }
}

/* ------------------------------------------------------------------ */
/* Recording, input checks, failures                                   */
/* ------------------------------------------------------------------ */
static void bad_aug(int n, double t, double *y, double *dy, double *p) {
    decay_aug(n, t, y, dy, p);
    dy[1] = NAN;
}

static void test_contract(void) {
    double pars[1] = {0.7};
    /* every step recorded, rows [y, S]; the last one is the returned y_aug */
    double y[3] = {2.0, 0.0, 1.0};
    init_output(4, 3);
    int rc = run_cvode_sens(1, 2, decay, NULL, decay_aug, CVS_STAGGERED, 0, 0.0, 2.0, y, pars, 1e-6, 1e-9, 0.0, 0,
                            NULL);
    int n = get_out_n();
    const double *last = get_out_y() + 3 * (n - 1);
    int ok = rc == 1 && n > 5 && get_out_t()[0] == 0.0 && get_out_t()[n - 1] == 2.0 && last[0] == y[0] &&
             last[1] == y[1] && last[2] == y[2];
    check("every step recorded, last row = y_aug", ok, 0.0, 0.0);
    free_output();

    /* run_cvode: the states alone */
    double x[1] = {2.0};
    set_model_fn_ptr(decay);
    init_output(4, 1);
    rc = run_cvode(1, 0.0, 2.0, x, pars, 1e-10, 1e-12, 0.0, 0, 1);
    check("run_cvode adams: decay at t = 2", rc == 1, fabs(x[0] - 2.0 * exp(-1.4)) / (2.0 * exp(-1.4)), 1e-8);
    free_output();

    double z[3] = {2.0, 0.0, 1.0};
    init_output(4, 3);
    rc = run_cvode_sens(1, 2, decay, NULL, decay_aug, 3, 0, 0.0, 2.0, z, pars, 1e-6, 1e-9, 0.0, 0, NULL);
    check("ism 3 (staggered1) is bad input", rc == -22, 0.0, 0.0);
    rc = run_cvode_sens(1, 2, decay, NULL, NULL, CVS_STAGGERED, 0, 0.0, 2.0, z, pars, 1e-6, 1e-9, 0.0, 0, NULL);
    check("no augmented RHS is bad input", rc == -22, 0.0, 0.0);
    double stats[CVS_N_STATS];
    rc = run_cvode_sens(1, 2, decay, NULL, bad_aug, CVS_STAGGERED, 0, 0.0, 2.0, z, pars, 1e-6, 1e-9, 0.0, 0, stats);
    printf("    (non-finite sensitivity RHS: flag %d)\n", rc);
    check("a non-finite sensitivity RHS fails with CV_*SRHSFUNC*", rc <= -41 && rc >= -44, 0.0, 0.0);
    free_output();
}

/* y'' = -p y and its sensitivity to p; the RHS sets the interrupt flag at evaluation
 * interrupt_at, as another thread would (interrupt.h). */
static long n_eval, interrupt_at;
static void osc(int n, double t, double *y, double *dy, double *p) {
    (void)n; (void)t;
    if (++n_eval == interrupt_at) mxs_interrupt = 1;
    dy[0] = y[1];
    dy[1] = -p[0] * y[0];
}
static void osc_aug(int n, double t, double *y, double *dy, double *p) {
    (void)n; (void)t;
    dy[0] = y[1];
    dy[1] = -p[0] * y[0];
    dy[2] = y[3];
    dy[3] = -p[0] * y[2] - y[0];
}
static int osc_run(int sens, int adams, double t_end, double *y) {
    double p[1] = {1.0};
    n_eval = 0;
    init_output(0, sens ? 4 : 2);
    set_model_fn_ptr(osc);
    int rc = sens ? run_cvode_sens(2, 1, osc, NULL, osc_aug, CVS_SIMULTANEOUS, adams, 0.0, t_end, y, p, 1e-8, 1e-8,
                                   0.0, 2000000000, NULL)
                  : run_cvode(2, 0.0, t_end, y, p, 1e-8, 1e-8, 0.0, 2000000000, adams);
    free_output();
    return rc;
}
static void test_interrupt(void) {
    for (int k = 0; k < 4; k++) {
        const int sens = k / 2, adams = k % 2;
        double ref[4] = {1, 0, 0, 0}, y[4] = {1, 0, 0, 0}, z[4] = {1, 0, 0, 0}, w[4] = {1, 0, 0, 0};
        interrupt_at = -1;
        osc_run(sens, adams, 10.0, ref);
        interrupt_at = 5000;
        int rc = osc_run(sens, adams, 1e12, z);
        long later = n_eval - interrupt_at;
        /* still set: the next solve doesn't start */
        int rc2 = osc_run(sens, adams, 1e12, w);
        int none = w[0] == 1.0 && n_eval < 10;
        mxs_interrupt = 0;
        interrupt_at = -1;
        int rc3 = osc_run(sens, adams, 10.0, y);
        check(sens ? "interrupted sensitivities: -97 soon after the flag" : "interrupted: -97 soon after the flag",
              rc == MXS_INTERRUPTED, (double)later, 100);
        check("  a solve started while it is set, then a reset",
              rc2 == MXS_INTERRUPTED && none && rc3 == 1 && memcmp(y, ref, sizeof y) == 0, 0, 0);
    }
}

int main(void) {
    test_decay();
    test_robertson();
    test_contract();
    test_interrupt();
    printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
