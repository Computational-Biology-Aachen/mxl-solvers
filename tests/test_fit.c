/* Fit drivers (MINPACK + experiments) on problems with known optima. Build and run with
 * `make test`. The model functions follow ModelFn: (n, t, y, dydt, pars). */
#include <math.h>
#include <stdint.h>
#include <stdio.h>

#include "fit_experiments.h"

int jacobian_init(int n_y, double *y0, int n_pars, double *pars, int n_theta, int *theta_idx,
                  int *log_flags, int n_targets, int *target_kind, int *target_index,
                  double *target_scale, int n_ovr, int *ovr_idx, int n_exp, int *exp_kind,
                  int *exp_n_seg, int *exp_n_points, int n_seg_total, double *seg_t_end,
                  double *seg_ovr, int n_points, double *data_t, double *data_y, int n_derived,
                  int solver_id, double rtol, double atol, double ss_tol, double ss_t_max,
                  double target_residual_norm, int progress_interval);
int jacobian_chunk(int maxfev);
int fit_init(int n_y, double *y0, int n_pars, double *pars, int n_fit, int *fit_idx, int *log_flags,
             int n_targets, int *target_kind, int *target_index, double *target_scale, int n_ovr,
             int *ovr_idx, int n_exp, int *exp_kind, int *exp_n_seg, int *exp_n_points,
             int n_seg_total, double *seg_t_end, double *seg_ovr, int n_points, double *data_t,
             double *data_y, int n_derived, int solver_id, double rtol, double atol, double ss_tol,
             double ss_t_max, double target_residual_norm, int progress_interval);
int fit_chunk(int maxfev);
void fit_get_params(double *out);
void fit_free(void);
void set_model_fn(intptr_t fn);
void jacobian_get_params(double *out);
double jacobian_get_residual_norm(void);
void jacobian_free(void);
void jacobian_set_plain_fn(intptr_t fn);
void jacobian_set_augmented_fn(intptr_t fn);
void jacobian_set_cancel_fn(intptr_t fn);
void jacobian_set_progress_fn(intptr_t fn);
int jacobian_set_priors(int n, int *col, int *transform, double *lo, double *hi, double *scale,
                        double *mult);
int jacobian_get_jacobian(double *out);
void set_forward_model_fn(intptr_t fn);
void set_adjoint_fn(intptr_t fn);
int adjoint_vjp(int n_y, double *y0, int n_pars, double *pars, int n_theta, int *theta_idx,
                int n_targets, int *target_kind, int *target_index, int n_ovr, int *ovr_idx,
                int n_exp, int *exp_kind, int *exp_n_seg, int *exp_n_points, int n_seg_total,
                double *seg_t_end, double *seg_ovr, int n_points, double *data_t,
                double *cotangent, int n_derived, int solver_id, double rtol, double atol,
                double ss_tol, double ss_t_max, double *out_pred, double *out_grad,
                double *out_lambda0);
int adjoint_init(int n_y, double *y0, int n_pars, double *pars, int n_theta, int *theta_idx,
                 int n_targets, int *target_kind, int *target_index, double *target_scale,
                 int n_ovr, int *ovr_idx, int n_exp, int *exp_kind, int *exp_n_seg,
                 int *exp_n_points, int n_seg_total, double *seg_t_end, double *seg_ovr,
                 int n_points, double *data_t, double *data_y, int n_derived, int solver_id,
                 double rtol, double atol, double ss_tol, double ss_t_max, double lr,
                 double beta1, double beta2, double eps, double target_residual_norm,
                 double grad_norm_tol, int plateau_patience, double plateau_min_delta,
                 int progress_interval);
int adjoint_chunk(int maxIterations);
double adjoint_get_residual_norm(void);
void adjoint_get_params(double *out);
void adjoint_free(void);
void set_derived_fn(intptr_t fn);
void set_derived_grad_fn(intptr_t fn);
double fit_get_residual_norm(void);
int fit_get_nfev(void);

static int failures;

static void check(const char *name, int ok, double err, double limit) {
    ok = ok && err <= limit;
    printf("%-40s %s  (err %.2e, limit %.0e)\n", name, ok ? "ok  " : "FAIL", err, limit);
    if (!ok) failures++;
}

/* x' = -k x */
static void decay(int n, double t, double *y, double *dy, double *p) {
    (void)n; (void)t;
    dy[0] = -p[0] * y[0];
}
/* Augmented with s = dx/dk: s' = -k s - x */
static void decay_aug(int n, double t, double *y, double *dy, double *p) {
    (void)n; (void)t;
    dy[0] = -p[0] * y[0];
    dy[1] = -p[0] * y[1] - y[0];
}

/* A <-> B with kf, kr; steady state A* = kr / (kf + kr) * (A0 + B0) */
static void isomer(int n, double t, double *y, double *dy, double *p) {
    (void)n; (void)t;
    double v = p[0] * y[0] - p[1] * y[1];
    dy[0] = -v;
    dy[1] = v;
}
/* Augmented: y = [A, B, dA/dkf, dB/dkf, dA/dkr, dB/dkr] (parameter-major, as the driver
 * reads sens[col * n_y + state]) */
static void isomer_aug(int n, double t, double *y, double *dy, double *p) {
    (void)n; (void)t;
    double v = p[0] * y[0] - p[1] * y[1];
    dy[0] = -v;
    dy[1] = v;
    for (int j = 0; j < 2; j++) {
        const double *s = y + 2 + 2 * j;
        double dv = p[0] * s[0] - p[1] * s[1] + (j == 0 ? y[0] : -y[1]);
        dy[2 + 2 * j] = -dv;
        dy[3 + 2 * j] = dv;
    }
}

/* Adjoint of decay: dlambda/dt = k lambda, -lambda^T df/dk = lambda x */
static void decay_adj(int n, double t, double *y, double *lam, double *p, double *dlam,
                      double *dtheta) {
    (void)n; (void)t;
    dlam[0] = p[0] * lam[0];
    dtheta[0] = lam[0] * y[0];
}

/* Derived target d = k x, gradient [dd/dx, dd/dk] */
static void decay_derived(int n, double t, double *y, double *out, double *p) {
    (void)n; (void)t;
    out[0] = p[0] * y[0];
}
static void decay_derived_grad(int n, double t, double *y, double *out, double *p) {
    (void)n; (void)t;
    out[0] = p[0];
    out[1] = y[0];
}

/* Adjoint of isomer, theta = (kf, kr) */
static void isomer_adj(int n, double t, double *y, double *lam, double *p, double *dlam,
                       double *dtheta) {
    (void)n; (void)t;
    /* f = (-v, v), v = kf A - kr B */
    double d = lam[1] - lam[0];
    dlam[0] = -p[0] * d;
    dlam[1] = p[1] * d;
    dtheta[0] = -d * y[0];
    dtheta[1] = d * y[1];
}

/* sum_j w_j x(t_j) and k x(t_j) for x = 2 exp(-k t), with every solver */
static void test_vjp_time_course(const char *name, int solver) {
    const double k = 0.7, x0 = 2.0;
    double t[4] = {0.5, 1.0, 2.0, 4.0}, w[8], pred[8], grad[1], lam0[1];
    double exact_k = 0.0, exact_x0 = 0.0;
    for (int j = 0; j < 4; j++) {
        double e = exp(-k * t[j]), wx = 1.0 + j, wd = 0.5 - j;
        w[j] = wx;     /* target 0: x */
        w[4 + j] = wd; /* target 1: d = k x */
        exact_k += wx * (-x0 * t[j] * e) + wd * (x0 * e - k * x0 * t[j] * e);
        exact_x0 += wx * e + wd * k * e;
    }
    double y0[1] = {x0}, pars[1] = {k}, seg_t_end[1] = {4.0};
    int theta[1] = {0}, kind[2] = {TARGET_STATE, TARGET_DERIVED}, idx[2] = {0, 0};
    int exp_kind[1] = {EXP_TIME_COURSE}, n_seg[1] = {1}, n_pts[1] = {4};
    set_forward_model_fn((intptr_t)decay);
    set_adjoint_fn((intptr_t)decay_adj);
    set_derived_fn((intptr_t)decay_derived);
    set_derived_grad_fn((intptr_t)decay_derived_grad);
    int rc = adjoint_vjp(1, y0, 1, pars, 1, theta, 2, kind, idx, 0, NULL, 1, exp_kind, n_seg,
                         n_pts, 1, seg_t_end, NULL, 4, t, w, 1, solver, 1e-10, 1e-12, 1e-10, 1e6,
                         pred, grad, lam0);
    double pred_err = fabs(pred[3] - x0 * exp(-k * 4.0)) + fabs(pred[7] - k * x0 * exp(-k * 4.0));
    double err = fabs(grad[0] - exact_k) / fabs(exact_k);
    err = fmax(err, fabs(lam0[0] - exact_x0) / fabs(exact_x0));
    check(name, rc == 0 && pred_err < 1e-7, err, 1e-6);
}

static void test_vjp_steady_state(void) {
    /* A* = kr / (kf + kr) (A0 + B0), so d A* / d kf = -kr / (kf + kr)^2 */
    double y0[2] = {1.0, 0.0}, pars[2] = {2.0, 1.0}, data_t[1] = {0.0}, seg_t_end[1] = {0.0};
    double w[1] = {1.0}, pred[1], grad[2], lam0[2];
    int theta[2] = {0, 1}, kind[1] = {TARGET_STATE}, idx[1] = {0};
    int exp_kind[1] = {EXP_STEADY_STATE}, n_seg[1] = {1}, n_pts[1] = {1};
    set_forward_model_fn((intptr_t)isomer);
    set_adjoint_fn((intptr_t)isomer_adj);
    int rc = adjoint_vjp(2, y0, 2, pars, 2, theta, 1, kind, idx, 0, NULL, 1, exp_kind, n_seg,
                         n_pts, 1, seg_t_end, NULL, 1, data_t, w, 0, SOLVER_RADAU5, 1e-10, 1e-12,
                         1e-12, 1e6, pred, grad, lam0);
    double err = fabs(grad[0] + 1.0 / 9.0) * 9.0;
    err = fmax(err, fabs(grad[1] - 2.0 / 9.0) * 4.5);
    /* lambda(0): d A* / d A0 = d A* / d B0 = kr / (kf + kr) */
    err = fmax(err, fabs(lam0[0] - 1.0 / 3.0) * 3.0 + fabs(lam0[1] - 1.0 / 3.0) * 3.0);
    check("adjoint vjp steady state", rc == 0, err, 1e-6);
}

/* x' = -k x + u, u overridden per protocol segment; theta = k */
static void decay_input(int n, double t, double *y, double *dy, double *p) {
    (void)n; (void)t;
    dy[0] = -p[0] * y[0] + p[1];
}
static void decay_input_adj(int n, double t, double *y, double *lam, double *p, double *dlam,
                            double *dtheta) {
    (void)n; (void)t; (void)p;
    dlam[0] = p[0] * lam[0];
    dtheta[0] = lam[0] * y[0];
}

/* Protocol with an override, a data point on a segment boundary and a second
 * experiment: the gradient against central differences of the predictions.
 * Small cotangents (1e-6) check that accuracy doesn't depend on their size. */
static void test_vjp_protocol(void) {
    double y0[1] = {1.0}, t[6] = {0.5, 1.0, 1.5, 2.5, 1.0, 2.0};
    double w[6] = {1e-6, -2e-6, 1.5e-6, 1e-6, 0.5e-6, 1e-6};
    double seg_t_end[4] = {1.0, 2.0, 3.0, 2.0}, seg_ovr[4] = {0.0, 2.0, 0.5, NAN};
    int theta[1] = {0}, kind[1] = {TARGET_STATE}, idx[1] = {0}, ovr[1] = {1};
    int exp_kind[2] = {EXP_TIME_COURSE, EXP_TIME_COURSE}, n_seg[2] = {3, 1}, n_pts[2] = {4, 2};
    double pred[6], grad[1], lam0[2];
    set_forward_model_fn((intptr_t)decay_input);
    set_adjoint_fn((intptr_t)decay_input_adj);
    double pars[2] = {0.8, 0.3};
    int rc = adjoint_vjp(1, y0, 2, pars, 1, theta, 1, kind, idx, 1, ovr, 2, exp_kind, n_seg,
                         n_pts, 4, seg_t_end, seg_ovr, 6, t, w, 0, SOLVER_RADAU5, 1e-12, 1e-14,
                         1e-10, 1e6, pred, grad, lam0);
    double fd = 0.0, h = 1e-4;
    for (int sgn = -1; sgn <= 1; sgn += 2) {
        double p2[2] = {0.8 + sgn * h, 0.3}, g2[1], l2[2], pr[6];
        adjoint_vjp(1, y0, 2, p2, 1, theta, 1, kind, idx, 1, ovr, 2, exp_kind, n_seg, n_pts, 4,
                    seg_t_end, seg_ovr, 6, t, w, 0, SOLVER_RADAU5, 1e-12, 1e-14, 1e-10, 1e6, pr,
                    g2, l2);
        for (int j = 0; j < 6; j++) fd += sgn * w[j] * pr[j] / (2 * h);
    }
    check("adjoint vjp protocol + experiments", rc == 0, fabs(grad[0] - fd) / fabs(fd), 1e-6);
}

/* x' = x^2 blows up at t = 1/x0: the failed solve must not look like a setup error */
static void blowup(int n, double t, double *y, double *dy, double *p) {
    (void)n; (void)t; (void)p;
    dy[0] = y[0] * y[0];
}
static void blowup_adj(int n, double t, double *y, double *lam, double *p, double *dlam,
                       double *dtheta) {
    (void)n; (void)t; (void)p;
    dlam[0] = -2.0 * y[0] * lam[0];
    dtheta[0] = 0.0;
}

static void test_vjp_solve_failure(void) {
    double y0[1] = {1.0}, pars[1] = {0.0}, t[1] = {4.0}, w[1] = {1.0}, seg_t_end[1] = {4.0};
    double pred[1], grad[1], lam0[1];
    int theta[1] = {0}, kind[1] = {TARGET_STATE}, idx[1] = {0};
    int exp_kind[1] = {EXP_TIME_COURSE}, n_seg[1] = {1}, n_pts[1] = {1};
    set_forward_model_fn((intptr_t)blowup);
    set_adjoint_fn((intptr_t)blowup_adj);
    int rc = adjoint_vjp(1, y0, 1, pars, 1, theta, 1, kind, idx, 0, NULL, 1, exp_kind, n_seg,
                         n_pts, 1, seg_t_end, NULL, 1, t, w, 0, SOLVER_RADAU5, 1e-8, 1e-10,
                         1e-10, 1e6, pred, grad, lam0);
    printf("%-40s %s  (rc %d)\n", "adjoint vjp solve failure code", rc <= -1000 ? "ok  " : "FAIL",
           rc);
    if (rc > -1000) failures++;
}

static void test_adam(void) {
    double k_true = 0.7, t[6], data[6];
    for (int j = 0; j < 6; j++) {
        t[j] = 0.5 * (j + 1);
        data[j] = 2.0 * exp(-k_true * t[j]);
    }
    double y0[1] = {2.0}, pars[1] = {1.2}, scale[1] = {1.0}, seg_t_end[1] = {3.0};
    int theta[1] = {0}, kind[1] = {TARGET_STATE}, idx[1] = {0};
    int exp_kind[1] = {EXP_TIME_COURSE}, n_seg[1] = {1}, n_pts[1] = {6};
    set_forward_model_fn((intptr_t)decay);
    set_adjoint_fn((intptr_t)decay_adj);
    int rc = adjoint_init(1, y0, 1, pars, 1, theta, 1, kind, idx, scale, 0, NULL, 1, exp_kind,
                          n_seg, n_pts, 1, seg_t_end, NULL, 6, t, data, 0, SOLVER_RADAU5, 1e-10,
                          1e-12, 1e-10, 1e6, 0.02, 0.9, 0.999, 1e-8, -1.0, 1e-9, 0, 0.0, 0);
    double before = adjoint_get_residual_norm();
    if (rc == 0) adjoint_chunk(2000);
    double out[1];
    adjoint_get_params(out);
    check("adjoint adam time course", rc == 0 && adjoint_get_residual_norm() < before,
          fabs(out[0] - k_true) / k_true, 1e-3);
    adjoint_free();
}


static int run(int (*chunk)(int));

/* ------------------------------------------------------------------ */
/* Contracts from NonlinearSolve.jl (least_squares_tests,             */
/* nonfinite_objective), optimistix (test_nonfinite_input) and         */
/* SciMLSensitivity / SUNDIALS (adjoint references)                    */
/* ------------------------------------------------------------------ */

static void check_rc(const char *name, int ok, int rc) {
    printf("%-40s %s  (rc %d)\n", name, ok ? "ok  " : "FAIL", rc);
    if (!ok) failures++;
}

/* fit_init / jacobian_init on x' = -k x with one time course of 6 points, with one argument
 * spoiled at a time. */
static int init_decay(int lmder, double k0, int n_fit, int *fit_idx, double scale, int target_index,
                      int n_points) {
    double t[6] = {0.5, 1, 1.5, 2, 2.5, 3}, data[6], y0[1] = {2.0}, pars[2] = {k0, 1.0};
    for (int j = 0; j < 6; j++) data[j] = 2.0 * exp(-0.7 * t[j]);
    double sc[1] = {scale}, seg_t_end[1] = {3.0};
    int logf[2] = {0, 0}, kind[1] = {TARGET_STATE}, idx[1] = {target_index};
    int exp_kind[1] = {EXP_TIME_COURSE}, n_seg[1] = {1}, n_pts[1] = {n_points};
    set_model_fn((intptr_t)decay);
    jacobian_set_plain_fn((intptr_t)decay);
    jacobian_set_augmented_fn((intptr_t)decay_aug);
    int rc = (lmder ? jacobian_init : fit_init)(1, y0, 2, pars, n_fit, fit_idx, logf, 1, kind, idx, sc, 0, NULL,
                                                1, exp_kind, n_seg, n_pts, 1, seg_t_end, NULL, n_points, t, data,
                                                0, SOLVER_RADAU5, 1e-10, 1e-12, 1e-10, 1e6, -1.0, 0);
    if (lmder) jacobian_free();
    else fit_free();
    return rc;
}

static void test_init_validation(void) {
    for (int lmder = 0; lmder < 2; lmder++) {
        int one[1] = {0}, out_of_range[1] = {5}, dup[2] = {0, 0}, both[2] = {0, 1};
        char name[64];
        const char *d = lmder ? "jacobian_init" : "fit_init";
        snprintf(name, sizeof name, "%s: valid input", d);
        check_rc(name, init_decay(lmder, 1.5, 1, one, 1.0, 0, 6) == 0, 0);
        int rc = init_decay(lmder, 1.5, 1, one, 0.0, 0, 6);
        snprintf(name, sizeof name, "%s: zero target scale -> -3", d);
        check_rc(name, rc == -3, rc);
        rc = init_decay(lmder, 1.5, 1, one, NAN, 0, 6);
        snprintf(name, sizeof name, "%s: NaN target scale -> -3", d);
        check_rc(name, rc == -3, rc);
        rc = init_decay(lmder, 1.5, 1, one, 1.0, 3, 6);
        snprintf(name, sizeof name, "%s: target index past n_y -> -3", d);
        check_rc(name, rc == -3, rc);
        rc = init_decay(lmder, 1.5, 1, out_of_range, 1.0, 0, 6);
        snprintf(name, sizeof name, "%s: fit index out of range -> -6", d);
        check_rc(name, rc == -6, rc);
        rc = init_decay(lmder, 1.5, 2, dup, 1.0, 0, 6);
        snprintf(name, sizeof name, "%s: repeated fit index -> -6", d);
        check_rc(name, rc == -6, rc);
        rc = init_decay(lmder, 1.5, 2, both, 1.0, 0, 1);
        snprintf(name, sizeof name, "%s: 2 parameters, 1 residual -> -7", d);
        check_rc(name, rc == -7, rc);
        rc = init_decay(lmder, NAN, 1, one, 1.0, 0, 6);
        snprintf(name, sizeof name, "%s: NaN initial value -> -2", d);
        check_rc(name, rc == -2, rc);
    }
}

/* A budget smaller than one lmdif iteration (n + 2 evaluations) still runs one, reporting 5
 * (budget used); it used to return 0, "improper input", without evaluating anything. */
static void test_small_budget(void) {
    int one[1] = {0};
    double t[6] = {0.5, 1, 1.5, 2, 2.5, 3}, data[6], y0[1] = {2.0}, pars[1] = {1.5};
    for (int j = 0; j < 6; j++) data[j] = 2.0 * exp(-0.7 * t[j]);
    double sc[1] = {1.0}, seg_t_end[1] = {3.0};
    int logf[1] = {0}, kind[1] = {TARGET_STATE}, idx[1] = {0};
    int exp_kind[1] = {EXP_TIME_COURSE}, n_seg[1] = {1}, n_pts[1] = {6};
    set_model_fn((intptr_t)decay);
    fit_init(1, y0, 1, pars, 1, one, logf, 1, kind, idx, sc, 0, NULL, 1, exp_kind, n_seg, n_pts, 1, seg_t_end,
             NULL, 6, t, data, 0, SOLVER_RADAU5, 1e-10, 1e-12, 1e-10, 1e6, -1.0, 0);
    int info = fit_chunk(1);
    check_rc("fit_chunk(1): evaluates, reports 5 (not 0)", info == 5 && fit_get_nfev() >= 3, info);
    fit_free();
}

/* A fit starting exactly at the optimum (zero residual) converges where it is. */
static void test_zero_residual_start(void) {
    int one[1] = {0};
    double t[6] = {0.5, 1, 1.5, 2, 2.5, 3}, data[6], y0[1] = {2.0}, pars[1] = {0.7};
    double sc[1] = {1.0}, seg_t_end[1] = {3.0};
    int logf[1] = {1}, kind[1] = {TARGET_STATE}, idx[1] = {0};
    int exp_kind[1] = {EXP_TIME_COURSE}, n_seg[1] = {1}, n_pts[1] = {6};
    set_model_fn((intptr_t)decay);
    /* data from the same solver and tolerance, so the residual is ~0 */
    for (int j = 0; j < 6; j++) data[j] = 2.0 * exp(-0.7 * t[j]);
    fit_init(1, y0, 1, pars, 1, one, logf, 1, kind, idx, sc, 0, NULL, 1, exp_kind, n_seg, n_pts, 1, seg_t_end,
             NULL, 6, t, data, 0, SOLVER_RADAU5, 1e-12, 1e-14, 1e-10, 1e6, -1.0, 0);
    int info = run(fit_chunk);
    double out[1];
    fit_get_params(out);
    check("lmdif from the optimum stays there", info >= 1 && info <= 4, fabs(out[0] - 0.7) / 0.7, 1e-8);
    fit_free();
}

/* NonlinearSolveBase nonfinite_objective: a derived target that is NaN for part of the parameter
 * range fails the evaluation (MxlPy #296: a rejected step, never a NaN residual or a penalty
 * plateau); at the start it is an init error naming the experiment. d = sqrt(k - 1) x. */
static void sqrt_derived(int n, double t, double *y, double *out, double *p) {
    (void)n; (void)t;
    out[0] = sqrt(p[0] - 1.0) * y[0];
}
int fit_failed_experiment(void);
int jacobian_failed_experiment(void);
static void test_nonfinite_residual(void) {
    int one[1] = {0};
    double t[3] = {0.5, 1, 1.5}, data[3] = {1, 1, 1}, y0[1] = {2.0}, pars[1] = {0.5}; /* k < 1 */
    double sc[1] = {1.0}, seg_t_end[1] = {1.5};
    int logf[1] = {0}, kind[1] = {TARGET_DERIVED}, idx[1] = {0};
    int exp_kind[1] = {EXP_TIME_COURSE}, n_seg[1] = {1}, n_pts[1] = {3};
    set_model_fn((intptr_t)decay);
    set_derived_fn((intptr_t)sqrt_derived);
    int rc = fit_init(1, y0, 1, pars, 1, one, logf, 1, kind, idx, sc, 0, NULL, 1, exp_kind, n_seg, n_pts, 1,
                      seg_t_end, NULL, 3, t, data, 1, SOLVER_RADAU5, 1e-8, 1e-10, 1e-10, 1e6, -1.0, 0);
    check_rc("NaN derived target at the start -> -9", rc == -9 && fit_failed_experiment() == 0, rc);
    fit_free();
    set_derived_fn((intptr_t)0);
}

/* A model that fails (its RHS non-finite) for k < 0.95, data from k = 1, fitted from k = 3 in
 * log space: trial steps into the failing region are rejected and the fit still finds k = 1. */
static int fails_seen = 0;
static void decay_fails_low(int n, double t, double *y, double *dy, double *p) {
    (void)n; (void)t;
    if (p[0] < 0.95) {
        fails_seen++;
        dy[0] = NAN;
        return;
    }
    dy[0] = -p[0] * y[0];
}
static void decay_fails_low_aug(int n, double t, double *y, double *dy, double *p) {
    (void)n; (void)t;
    if (p[0] < 0.95) {
        dy[0] = dy[1] = NAN;
        return;
    }
    dy[0] = -p[0] * y[0];
    dy[1] = -p[0] * y[1] - y[0];
}
static void test_rejected_steps(int lmder) {
    int one[1] = {0};
    double t[6] = {0.5, 1, 2, 3, 4, 5}, data[6], y0[1] = {2.0}, pars[1] = {3.0};
    double sc[1] = {1.0}, seg_t_end[1] = {5.0};
    int logf[1] = {1}, kind[1] = {TARGET_STATE}, idx[1] = {0};
    int exp_kind[1] = {EXP_TIME_COURSE}, n_seg[1] = {1}, n_pts[1] = {6};
    for (int j = 0; j < 6; j++) data[j] = 2.0 * exp(-1.0 * t[j]);
    fails_seen = 0;
    double out[1] = {0};
    int info;
    if (lmder) {
        jacobian_set_plain_fn((intptr_t)decay_fails_low);
        jacobian_set_augmented_fn((intptr_t)decay_fails_low_aug);
        jacobian_init(1, y0, 1, pars, 1, one, logf, 1, kind, idx, sc, 0, NULL, 1, exp_kind, n_seg, n_pts, 1,
                      seg_t_end, NULL, 6, t, data, 0, SOLVER_RADAU5, 1e-10, 1e-12, 1e-10, 1e6, -1.0, 0);
        info = run(jacobian_chunk);
        jacobian_get_params(out);
        jacobian_free();
    } else {
        set_model_fn((intptr_t)decay_fails_low);
        fit_init(1, y0, 1, pars, 1, one, logf, 1, kind, idx, sc, 0, NULL, 1, exp_kind, n_seg, n_pts, 1,
                 seg_t_end, NULL, 6, t, data, 0, SOLVER_RADAU5, 1e-10, 1e-12, 1e-10, 1e6, -1.0, 0);
        info = run(fit_chunk);
        fit_get_params(out);
        fit_free();
    }
    printf("  (%d failing RHS evaluations seen)\n", fails_seen);
    check(lmder ? "lmder rejects failing steps, finds k" : "lmdif rejects failing steps, finds k",
          info >= 1 && info <= 4, fabs(out[0] - 1.0), 1e-6);
}

/* EXP_MAX_REJECTED failed evaluations in a row stop with EXP_EVAL_FAILED; a feasible one in
 * between resets the count and raises the infeasible value above its residuals. */
static void test_rejection_cap(void) {
    ExpRejection r;
    exp_rejection_init(&r);
    double f[2] = {3.0, -4.0};
    int rc = exp_rejection_apply(&r, 2, f, -1, 0);
    int ok = rc == 0 && r.infeasible_value == 1e5 && f[0] == 3.0;
    f[0] = 1e3;
    exp_rejection_apply(&r, 2, f, -1, 0);
    ok &= r.infeasible_value == 1e6;
    for (int k = 0; k < EXP_MAX_REJECTED - 1; k++) ok &= exp_rejection_apply(&r, 2, f, 2, 0) == 0;
    ok &= f[0] == 1e6 && f[1] == 1e6 && r.failed_exp == 2;
    f[0] = f[1] = 1.0;
    ok &= exp_rejection_apply(&r, 2, f, -1, 0) == 0 && r.consecutive == 0; /* reset */
    for (int k = 0; k < EXP_MAX_REJECTED - 1; k++) exp_rejection_apply(&r, 2, f, 0, 0);
    ok &= exp_rejection_apply(&r, 2, f, 0, 0) == EXP_EVAL_FAILED;
    /* an infeasible prior row is rejected without counting */
    exp_rejection_init(&r);
    for (int k = 0; k < 3 * EXP_MAX_REJECTED; k++) ok &= exp_rejection_apply(&r, 2, f, -1, 1) == 0;
    check_rc("rejected steps: cap, reset, prior rows uncounted", ok, 0);
}

/* optimistix: a non-finite gradient must stop Adam without corrupting its parameters. */
static void nan_adj(int n, double t, double *y, double *lam, double *p, double *dlam, double *dtheta) {
    (void)n; (void)t; (void)y; (void)p;
    dlam[0] = p[0] * lam[0];
    dtheta[0] = NAN;
}
static void test_adam_nonfinite(void) {
    double t[3] = {0.5, 1, 1.5}, data[3], y0[1] = {2.0}, pars[1] = {1.2}, scale[1] = {1.0}, seg_t_end[1] = {1.5};
    for (int j = 0; j < 3; j++) data[j] = 2.0 * exp(-0.7 * t[j]);
    int theta[1] = {0}, kind[1] = {TARGET_STATE}, idx[1] = {0};
    int exp_kind[1] = {EXP_TIME_COURSE}, n_seg[1] = {1}, n_pts[1] = {3};
    set_forward_model_fn((intptr_t)decay);
    set_adjoint_fn((intptr_t)nan_adj);
    int rc = adjoint_init(1, y0, 1, pars, 1, theta, 1, kind, idx, scale, 0, NULL, 1, exp_kind, n_seg, n_pts, 1,
                          seg_t_end, NULL, 3, t, data, 0, SOLVER_RADAU5, 1e-10, 1e-12, 1e-10, 1e6, 0.02, 0.9, 0.999,
                          1e-8, -1.0, 1e-9, 0, 0.0, 0);
    /* The first step runs inside adjoint_init: it must refuse (-6) instead of moving k to NaN. */
    double out[1] = {0};
    adjoint_get_params(out);
    check_rc("Adam NaN gradient: init refuses", rc == -6, rc);
    adjoint_free();
}

/* SUNDIALS cvsLotkaVolterra_ASA.out: p = [1.5, 1, 3, 1], u0 = [1, 1], tf = 10,
 * g = 1/2 |1 - u(tf)|^2. Golden dg/du0 and dg/dp from CVODES at rtol 1e-10, atol 1e-14. */
static void lv(int n, double t, double *u, double *du, double *p) {
    (void)n; (void)t;
    du[0] = p[0] * u[0] - p[1] * u[0] * u[1];
    du[1] = -p[2] * u[1] + p[3] * u[0] * u[1];
}
static void lv_adj(int n, double t, double *u, double *lam, double *p, double *dlam, double *dtheta) {
    (void)n; (void)t;
    /* dlam = -J^T lam, dtheta = -lam^T df/dp */
    const double J00 = p[0] - p[1] * u[1], J01 = -p[1] * u[0], J10 = p[3] * u[1], J11 = -p[2] + p[3] * u[0];
    dlam[0] = -(J00 * lam[0] + J10 * lam[1]);
    dlam[1] = -(J01 * lam[0] + J11 * lam[1]);
    dtheta[0] = -lam[0] * u[0];
    dtheta[1] = lam[0] * u[0] * u[1];
    dtheta[2] = lam[1] * u[1];
    dtheta[3] = -lam[1] * u[0] * u[1];
}
static void test_vjp_sundials_lotka_volterra(int solver, const char *name) {
    double y0[2] = {1, 1}, pars[4] = {1.5, 1, 3, 1}, t[1] = {10.0}, seg_t_end[1] = {10.0};
    int theta[4] = {0, 1, 2, 3}, kind[2] = {TARGET_STATE, TARGET_STATE}, idx[2] = {0, 1};
    int exp_kind[1] = {EXP_TIME_COURSE}, n_seg[1] = {1}, n_pts[1] = {1};
    double w[2] = {0, 0}, pred[2], grad[4], lam0[2];
    set_forward_model_fn((intptr_t)lv);
    set_adjoint_fn((intptr_t)lv_adj);
    adjoint_vjp(2, y0, 4, pars, 4, theta, 2, kind, idx, 0, NULL, 1, exp_kind, n_seg, n_pts, 1, seg_t_end, NULL, 1,
                t, w, 0, solver, 1e-10, 1e-14, 1e-10, 1e6, pred, grad, lam0);
    w[0] = pred[0] - 1.0; /* dg/du(tf) = u(tf) - 1 */
    w[1] = pred[1] - 1.0;
    int rc = adjoint_vjp(2, y0, 4, pars, 4, theta, 2, kind, idx, 0, NULL, 1, exp_kind, n_seg, n_pts, 1, seg_t_end,
                         NULL, 1, t, w, 0, solver, 1e-10, 1e-14, 1e-10, 1e6, pred, grad, lam0);
    const double u_ref[2] = {1.026344801589377, 0.9096910639243128};
    const double du0_ref[2] = {0.2995996056786226, -0.01415181416922305};
    const double dp_ref[4] = {0.6219617362820864, 0.06800142032161892, 0.1691765074712130, 0.2725607529639176};
    double err = 0;
    for (int i = 0; i < 2; i++) err = fmax(err, fabs(pred[i] - u_ref[i]) / fabs(u_ref[i]));
    for (int i = 0; i < 2; i++) err = fmax(err, fabs(lam0[i] - du0_ref[i]) / fabs(du0_ref[i]));
    for (int i = 0; i < 4; i++) err = fmax(err, fabs(grad[i] - dp_ref[i]) / fabs(dp_ref[i]));
    /* LSODA's forward solution is the least accurate at this tolerance. */
    check(name, rc == 0, err, solver == SOLVER_LSODA ? 1e-5 : 1e-6);
}

/* SciMLSensitivity Core6 steady_state.jl: f = [p1 + p2 u1, p3 u1 + p4 u2], p = [2, -2, 1, -4],
 * u* = [-p1/p2, p1 p3 / (p2 p4)] = [1, 1/4], whatever u0 is: d u* / d u0 = 0. */
static void ss_lin(int n, double t, double *u, double *du, double *p) {
    (void)n; (void)t;
    du[0] = p[0] + p[1] * u[0];
    du[1] = p[2] * u[0] + p[3] * u[1];
}
static void ss_lin_adj(int n, double t, double *u, double *lam, double *p, double *dlam, double *dtheta) {
    (void)n; (void)t;
    dlam[0] = -(p[1] * lam[0] + p[2] * lam[1]);
    dlam[1] = -(p[3] * lam[1]);
    dtheta[0] = -lam[0];
    dtheta[1] = -lam[0] * u[0];
    dtheta[2] = -lam[1] * u[0];
    dtheta[3] = -lam[1] * u[1];
}
static void test_vjp_steady_state_linear(void) {
    double y0[2] = {0, 0}, pars[4] = {2, -2, 1, -4}, data_t[1] = {0}, seg_t_end[1] = {0};
    double w[2] = {1.0, 1.0}, pred[2], grad[4], lam0[2];
    int theta[4] = {0, 1, 2, 3}, kind[2] = {TARGET_STATE, TARGET_STATE}, idx[2] = {0, 1};
    int exp_kind[1] = {EXP_STEADY_STATE}, n_seg[1] = {1}, n_pts[1] = {1};
    set_forward_model_fn((intptr_t)ss_lin);
    set_adjoint_fn((intptr_t)ss_lin_adj);
    int rc = adjoint_vjp(2, y0, 4, pars, 4, theta, 2, kind, idx, 0, NULL, 1, exp_kind, n_seg, n_pts, 1, seg_t_end,
                         NULL, 1, data_t, w, 0, SOLVER_RADAU5, 1e-10, 1e-12, 1e-12, 1e6, pred, grad, lam0);
    /* d(u1* + u2*)/dp = (0.5 + 0.125, 0.5 + 0.125, 0.25, 0.0625) */
    const double ref[4] = {0.625, 0.625, 0.25, 0.0625};
    double err = fabs(pred[0] - 1.0) + fabs(pred[1] - 0.25) * 4;
    for (int i = 0; i < 4; i++) err = fmax(err, fabs(grad[i] - ref[i]) / ref[i]);
    check("adjoint vjp steady state (analytic dg/dp)", rc == 0, err, 1e-6);
    check("adjoint vjp steady state: du*/du0 = 0", rc == 0, fabs(lam0[0]) + fabs(lam0[1]), 1e-7);
}

/* SciMLSensitivity physical_ode_regression: a falling mass u = [x, v], x' = v, v' = -g; loss
 * sum_t x(t) over t = 0, 0.05, ..., 2 (41 points, the first at t0). d/dg = -1/2 sum t^2 =
 * -27.675, and the unused mass parameter has a gradient of exactly 0. */
static void fall(int n, double t, double *u, double *du, double *p) {
    (void)n; (void)t; (void)p;
    du[0] = u[1];
    du[1] = -p[0];
}
static void fall_adj(int n, double t, double *u, double *lam, double *p, double *dlam, double *dtheta) {
    (void)n; (void)t; (void)u; (void)p;
    dlam[0] = 0.0;      /* -J^T lam with J = [[0, 1], [0, 0]] */
    dlam[1] = -lam[0];
    dtheta[0] = lam[1]; /* -lam^T df/dg, df/dg = (0, -1) */
    dtheta[1] = 0.0;    /* the mass doesn't appear */
}
static void test_vjp_falling_mass(int solver, const char *name) {
    double t[41], w[41], pred[41], grad[2], lam0[2], y0[2] = {1, 0}, pars[2] = {9.81, 1.0}, seg_t_end[1] = {2.0};
    for (int j = 0; j < 41; j++) {
        t[j] = 0.05 * j;
        w[j] = 1.0;
    }
    int theta[2] = {0, 1}, kind[1] = {TARGET_STATE}, idx[1] = {0};
    int exp_kind[1] = {EXP_TIME_COURSE}, n_seg[1] = {1}, n_pts[1] = {41};
    set_forward_model_fn((intptr_t)fall);
    set_adjoint_fn((intptr_t)fall_adj);
    int rc = adjoint_vjp(2, y0, 2, pars, 2, theta, 1, kind, idx, 0, NULL, 1, exp_kind, n_seg, n_pts, 1, seg_t_end,
                         NULL, 41, t, w, 0, solver, 1e-12, 1e-14, 1e-10, 1e6, pred, grad, lam0);
    double err = fabs(grad[0] + 27.675) / 27.675;
    err = fmax(err, fabs(pred[0] - 1.0)); /* the point at t0 is y0 */
    check(name, rc == 0 && grad[1] == 0.0, err, 1e-8);
    /* d loss / d x0 = 41 points, d loss / d v0 = sum t = 41 */
    check("  ... and lambda(0) = (41, sum t)", rc == 0, fabs(lam0[0] - 41) / 41 + fabs(lam0[1] - 41) / 41, 1e-8);
}

static int run(int (*chunk)(int)) {
    int info = 0;
    for (int i = 0; i < 20 && (info == 0 || info == 5); i++) info = chunk(50);
    return info;
}

/* lmder (forward sensitivities) or lmdif (finite differences) with RADAU5 or LSODA */
static void test_time_course(const char *name, int lmder, int solver, int log_space) {
    double k_true = 0.7, t[6], data[6];
    for (int j = 0; j < 6; j++) {
        t[j] = 0.5 * (j + 1);
        data[j] = 2.0 * exp(-k_true * t[j]);
    }
    double y0[1] = {2.0}, pars[1] = {1.5}, scale[1] = {1.0}, seg_t_end[1] = {3.0};
    int theta[1] = {0}, logf[1] = {log_space}, kind[1] = {TARGET_STATE}, idx[1] = {0};
    int exp_kind[1] = {EXP_TIME_COURSE}, n_seg[1] = {1}, n_pts[1] = {6};
    int (*init)(int, double *, int, double *, int, int *, int *, int, int *, int *, double *, int,
                int *, int, int *, int *, int *, int, double *, double *, int, double *, double *,
                int, int, double, double, double, double, double, int) =
        lmder ? jacobian_init : fit_init;
    set_model_fn((intptr_t)decay);
    jacobian_set_plain_fn((intptr_t)decay);
    jacobian_set_augmented_fn((intptr_t)decay_aug);
    int rc = init(1, y0, 1, pars, 1, theta, logf, 1, kind, idx, scale, 0, NULL, 1, exp_kind, n_seg,
                  n_pts, 1, seg_t_end, NULL, 6, t, data, 0, solver, 1e-10, 1e-12, 1e-10, 1e6, -1.0, 0);
    int info = rc == 0 ? run(lmder ? jacobian_chunk : fit_chunk) : -1;
    double out[1];
    if (lmder) jacobian_get_params(out);
    else fit_get_params(out);
    /* lmdif's finite differences limit its precision */
    check(name, rc == 0 && info >= 1 && info <= 4, fabs(out[0] - k_true) / k_true, lmder ? 1e-8 : 1e-6);
    if (lmder) jacobian_free();
    else fit_free();
}

/* Cancels at its `cancel_at`-th poll (one poll per evaluation, see jacobian_set_cancel_fn) */
static int cancel_polls, cancel_at;
static int cancel_after(void) { return ++cancel_polls >= cancel_at; }
/* The parameter of the last evaluation, and whether it was a residual (1) or a Jacobian (2) */
static double last_k;
static int last_kind;
static void decay_recording(int n, double t, double *y, double *dy, double *p) {
    last_k = p[0];
    last_kind = 1;
    decay(n, t, y, dy, p);
}
static void decay_aug_recording(int n, double t, double *y, double *dy, double *p) {
    last_k = p[0];
    last_kind = 2;
    decay_aug(n, t, y, dy, p);
}

/* jacobian_init on x' = -k x from k0, with the cancel function polling */
static int init_cancelled_decay(double k0) {
    double t[6], data[6], y0[1] = {2.0}, pars[1] = {k0}, scale[1] = {1.0}, seg_t_end[1] = {3.0};
    for (int j = 0; j < 6; j++) {
        t[j] = 0.5 * (j + 1);
        data[j] = 2.0 * exp(-0.7 * t[j]);
    }
    int theta[1] = {0}, logf[1] = {0}, kind[1] = {TARGET_STATE}, idx[1] = {0};
    int exp_kind[1] = {EXP_TIME_COURSE}, n_seg[1] = {1}, n_pts[1] = {6};
    jacobian_set_plain_fn((intptr_t)decay_recording);
    jacobian_set_augmented_fn((intptr_t)decay_aug_recording);
    jacobian_set_cancel_fn((intptr_t)cancel_after);
    return jacobian_init(1, y0, 1, pars, 1, theta, logf, 1, kind, idx, scale, 0, NULL, 1, exp_kind,
                         n_seg, n_pts, 1, seg_t_end, NULL, 6, t, data, 0, SOLVER_RADAU5, 1e-10,
                         1e-12, 1e-10, 1e6, -1.0, 0);
}

/* The residual norm jacobian_init evaluates at k */
static double residual_norm_at(double k) {
    cancel_polls = 0;
    cancel_at = 1 << 30;
    int rc = init_cancelled_decay(k);
    double norm = rc == 0 ? jacobian_get_residual_norm() : NAN;
    jacobian_free();
    return norm;
}

static void test_cancel(void) {
    /* Polls: jacobian_init's residual (1), lmder's first residual (2), its Jacobian (3), the first
     * trial point (4). Cancelling at the trial keeps the start. */
    cancel_polls = 0;
    cancel_at = 4;
    int rc = init_cancelled_decay(1.5);
    int info = rc == 0 ? jacobian_chunk(100) : 0;
    double out[1];
    jacobian_get_params(out);
    check_rc("lmder cancelled at a trial point", rc == 0 && info == -3 && cancel_polls == 4, info);
    check("  ... keeps the last accepted point", rc == 0 && last_kind == 1 && last_k != 1.5,
          fabs(out[0] - 1.5), 0.0);
    jacobian_free();

    /* Later, a few steps in: at a Jacobian (at x) or a trial point (rejected ones shift the
     * order, so the kind is recorded) */
    int kinds = 0;
    for (int at = 8; at <= 11; at++) {
        cancel_polls = 0;
        cancel_at = at;
        rc = init_cancelled_decay(1.5);
        info = rc == 0 ? jacobian_chunk(100) : 0;
        jacobian_get_params(out);
        double norm = jacobian_get_residual_norm(), k = last_k;
        int kind = last_kind;
        kinds |= kind;
        jacobian_free();
        char name[64];
        snprintf(name, sizeof name, "lmder cancelled at poll %d", at);
        check_rc(name, rc == 0 && info == -3 && cancel_polls == at, info);
        /* x is an accepted point: the norm reported belongs to it, and it improved on the start */
        double at_out = residual_norm_at(out[0]);
        check("  ... reports the norm of its parameters", norm < residual_norm_at(1.5),
              fabs(norm - at_out) / at_out, 1e-12);
        if (kind == 1) check("  ... not the cancelled trial point", out[0] != k, 0.0, 0.0);
        else check("  ... the point of the cancelled Jacobian", 1, fabs(out[0] - k), 0.0);
    }
    check_rc("  ... at both kinds of evaluation", kinds == 3, kinds);

    /* Unregistered, the fit runs to convergence */
    jacobian_set_cancel_fn(0);
    test_time_course("lmder after unregistering the cancel fn", 1, SOLVER_RADAU5, 0);
}


/* ------------------------------------------------------------------ */
/* Priors (jacobian_set_priors): rows after the data rows              */
/* ------------------------------------------------------------------ */

/* x' = -k x, augmented for theta = (k, q): q only enters the priors, so its data column is 0 and
 * the residual norm as a function of q is the data norm plus the prior rows on q. The model
 * records the largest q it is evaluated at, and fails (NaN) while `kq_fail` is set. */
static double kq_max_q;
static int kq_fail;
static void kq_plain(int n, double t, double *y, double *dy, double *p) {
    (void)n; (void)t;
    if (p[1] > kq_max_q) kq_max_q = p[1];
    dy[0] = kq_fail ? NAN : -p[0] * y[0];
}
static void kq_aug(int n, double t, double *y, double *dy, double *p) {
    (void)n; (void)t;
    if (p[1] > kq_max_q) kq_max_q = p[1];
    dy[0] = kq_fail ? NAN : -p[0] * y[0];
    dy[1] = -p[0] * y[1] - y[0];
    dy[2] = -p[0] * y[2];
}

/* jacobian_init for theta = (k, q) on 6 points of x = 2 exp(-0.7 t), with target scale `scale`,
 * `n_points` of them used, q log-fitted if `logq`. Priors are whatever jacobian_set_priors left
 * pending. */
static int init_kq(double k, double q, int logq, double scale, int n_points, int progress) {
    double t[6], data[6], y0[1] = {2.0}, pars[2] = {k, q}, sc[1] = {scale}, seg_t_end[1] = {3.0};
    for (int j = 0; j < 6; j++) {
        t[j] = 0.5 * (j + 1);
        data[j] = 2.0 * exp(-0.7 * t[j]);
    }
    int theta[2] = {0, 1}, logf[2] = {0, logq}, kind[1] = {TARGET_STATE}, idx[1] = {0};
    int exp_kind[1] = {EXP_TIME_COURSE}, n_seg[1] = {1}, n_pts[1] = {n_points};
    jacobian_set_plain_fn((intptr_t)kq_plain);
    jacobian_set_augmented_fn((intptr_t)kq_aug);
    return jacobian_init(1, y0, 2, pars, 2, theta, logf, 1, kind, idx, sc, 0, NULL, 1, exp_kind, n_seg,
                         n_pts, 1, seg_t_end, NULL, n_points, t, data, 0, SOLVER_RADAU5, 1e-10, 1e-12,
                         1e-10, 1e6, -1.0, progress);
}

static int set_one_prior(int col, int transform, double lo, double hi, double scale, double mult) {
    int c[1] = {col}, tr[1] = {transform};
    double l[1] = {lo}, h[1] = {hi}, s[1] = {scale}, mu[1] = {mult};
    return jacobian_set_priors(1, c, tr, l, h, s, mu);
}

static double transform_u(int tr, double q) { return tr == 0 ? q : tr == 1 ? log(q) : log10(q); }
/* u as jacobian_wrapper.c computes it: from x = ln q directly on a log-fitted column, so a kink
 * is hit exactly (log10(q) and ln(q) / ln 10 can differ in the last bit) */
static double c_u(int logq, int tr, double q) {
    return logq && tr == 2 ? log(q) / 2.302585092994045684 : transform_u(tr, q);
}

/* The prior row on q at q, through the residual norm only (no formula of the prior involved):
 * its square is the norm squared minus the data part, its sign the side of [lo, hi]. */
static double prior_residual(int logq, int tr, double lo, double hi, double scale, double mult,
                             double q, double data_sq) {
    set_one_prior(1, tr, lo, hi, scale, mult);
    int rc = init_kq(0.7, q, logq, 1.0, 6, 0);
    double norm = jacobian_get_residual_norm();
    jacobian_free();
    if (rc != 0) return NAN;
    double u = transform_u(tr, q), sq = norm * norm - data_sq;
    double r = sqrt(sq > 0.0 ? sq : 0.0);
    return u > hi ? r : u < lo ? -r : 0.0;
}

/* The analytic prior entry d r / d x_q of jacobian_get_jacobian at q (x_q = ln q if logq) */
static double prior_derivative(int logq, int tr, double lo, double hi, double scale, double mult,
                               double q) {
    set_one_prior(1, tr, lo, hi, scale, mult);
    double out[7 * 2];
    int rc = init_kq(0.7, q, logq, 1.0, 6, 0);
    rc = rc == 0 ? jacobian_get_jacobian(out) : rc;
    jacobian_free();
    return rc == 0 ? out[6 + 1 * 7] : NAN;
}

/* Every transform on a linear and a log-fitted column, against central differences left of,
 * right of and inside [lo, hi]; at the kinks the slope is the inside one, 0, and a Normal prior
 * (lo = hi) has none. */
static void test_prior_jacobian(void) {
    jacobian_set_priors(0, NULL, NULL, NULL, NULL, NULL, NULL);
    init_kq(0.7, 3.0, 0, 1.0, 6, 0);
    double data_norm = jacobian_get_residual_norm(), data_sq = data_norm * data_norm;
    jacobian_free();
    const char *trs[3] = {"id", "ln", "log10"};
    const double scale = 0.5, mult = 1.7;
    for (int logq = 0; logq < 2; logq++) {
        for (int tr = 0; tr < 3; tr++) {
            double lo = transform_u(tr, 2.0), hi = transform_u(tr, 4.0);
            double worst = 0.0;
            /* left, inside, right, and both sides of the Normal's centre */
            const double qs[3] = {1.5, 3.0, 5.0};
            for (int normal = 0; normal < 2; normal++) {
                double l = normal ? transform_u(tr, 3.0) : lo, h = normal ? l : hi;
                for (int i = 0; i < 3; i++) {
                    double q = normal ? 3.0 + (i - 1) * 0.5 : qs[i];
                    double x = logq ? log(q) : q, step = 1e-5 * fabs(x);
                    double qp = logq ? exp(x + step) : x + step, qm = logq ? exp(x - step) : x - step;
                    double fd = (prior_residual(logq, tr, l, h, scale, mult, qp, data_sq) -
                                 prior_residual(logq, tr, l, h, scale, mult, qm, data_sq)) /
                                (2 * step);
                    double an = prior_derivative(logq, tr, l, h, scale, mult, q);
                    double err = fabs(an - fd) / (fabs(fd) > 1e-3 ? fabs(fd) : 1.0);
                    if (!(err <= worst)) worst = err; /* NaN counts */
                }
            }
            char name[64];
            snprintf(name, sizeof name, "prior Jacobian %s, %s column", trs[tr], logq ? "log" : "linear");
            check(name, 1, worst, 1e-6);
            /* At the kinks: exactly the inside slope 0 */
            double kl = c_u(logq, tr, 2.0), kh = c_u(logq, tr, 4.0);
            double k_lo = prior_derivative(logq, tr, kl, kh, scale, mult, 2.0);
            double k_hi = prior_derivative(logq, tr, kl, kh, scale, mult, 4.0);
            check("  ... 0 at both kinks", k_lo == 0.0 && k_hi == 0.0, fabs(k_lo) + fabs(k_hi), 0.0);
            /* A Normal at its centre: mult / scale * du/dx, not 0 */
            double c = prior_derivative(logq, tr, transform_u(tr, 3.0), transform_u(tr, 3.0), scale, mult, 3.0);
            double du = tr == 0 ? (logq ? 3.0 : 1.0)
                        : tr == 1 ? (logq ? 1.0 : 1.0 / 3.0)
                                  : (logq ? 1.0 / log(10.0) : 1.0 / (3.0 * log(10.0)));
            double want = mult / scale * du;
            check("  ... Normal at its centre: mult/scale du/dx", 1, fabs(c - want) / want, 1e-12);
        }
    }
}

/* Progress norms of every evaluation; the progress function also clears kq_fail */
static double prog_norm[4096];
static int prog_n;
static void record_progress(int nfev, double norm) {
    (void)nfev;
    if (prog_n < 4096) prog_norm[prog_n++] = norm;
    kq_fail = 0;
}

/* A Normal prior pulls q to 5 through a hard box [0, 1]. The box is no residual row but a bound
 * for lmder_bc: the fit converges with q exactly on 1 and k at the data's 0.7, without a single
 * simulation or infeasible trial point outside the box. At the optimum the residual norm is the
 * Normal row's |1 - 5| / 1 = 4 alone (the data fit exactly). */
static void test_prior_hard_box(void) {
    int col[2] = {1, 1}, tr[2] = {0, 0};
    double lo[2] = {5.0, 0.0}, hi[2] = {5.0, 1.0}, sc[2] = {1.0, 0.0}, mu[2] = {1.0, 1.0};
    const int m = 6 + 1;
    for (int fail_first = 0; fail_first < 2; fail_first++) {
        jacobian_set_priors(2, col, tr, lo, hi, sc, mu);
        jacobian_set_progress_fn((intptr_t)record_progress);
        prog_n = 0;
        kq_max_q = 0.0;
        /* The init evaluation fails: an error naming the experiment (MxlPy #296) */
        kq_fail = fail_first;
        int rc = init_kq(1.5, 0.5, 0, 1.0, 6, 1);
        if (fail_first) {
            kq_fail = 0;
            jacobian_set_progress_fn(0);
            check_rc("hard box: a failed start solve -> -9", rc == -9 && jacobian_failed_experiment() == 0, rc);
            continue;
        }
        int info = rc == 0 ? run(jacobian_chunk) : -1;
        double out[2];
        jacobian_get_params(out);
        double norm = jacobian_get_residual_norm();
        jacobian_free();
        jacobian_set_progress_fn(0);
        int n_infeasible = 0;
        for (int i = 0; i < prog_n; i++) n_infeasible += prog_norm[i] / sqrt((double)m) >= 1e4;
        char name[64];
        snprintf(name, sizeof name, "hard box binds, q on it%s", fail_first ? " (failed first solve)" : "");
        check(name, rc == 0 && info >= 1 && info <= 4 && out[1] == 1.0, fabs(out[1] - 1.0), 0.0);
        check("  ... k at the data's 0.7", rc == 0, fabs(out[0] - 0.7) / 0.7, 1e-6);
        check("  ... the box adds no row: norm 4", rc == 0, fabs(norm - 4.0) / 4.0, 1e-6);
        check("  ... never simulated outside the box", kq_max_q <= 1.0, 0.0, 0.0);
        check_rc("  ... no infeasible trial point", n_infeasible == 0, n_infeasible);
    }

    /* Boxes are intersected per column; an empty one, or a start outside it, fails init (-2) */
    double lo2[2] = {0.0, 0.6}, hi2[2] = {1.0, 2.0}, sc2[2] = {0.0, 0.0};
    jacobian_set_priors(2, col, tr, lo2, hi2, sc2, mu);
    int rc = init_kq(1.5, 0.5, 0, 1.0, 6, 0);
    jacobian_free();
    check_rc("start outside the intersected box: -2", rc == -2, rc);
    double lo3[2] = {0.0, 2.0}, hi3[2] = {1.0, 3.0};
    jacobian_set_priors(2, col, tr, lo3, hi3, sc2, mu);
    rc = init_kq(1.5, 0.5, 0, 1.0, 6, 0);
    jacobian_free();
    check_rc("empty box: -2", rc == -2, rc);
    /* q log-fitted: a box [0, 1] on q is (-inf, 0] on x = ln q */
    double lo4[1] = {0.0}, hi4[1] = {1.0}, sc4[1] = {0.0};
    jacobian_set_priors(1, col, tr, lo4, hi4, sc4, mu);
    rc = init_kq(1.5, 0.5, 1, 1.0, 6, 0);
    int info = rc == 0 ? run(jacobian_chunk) : -1;
    double out[2];
    jacobian_get_params(out);
    jacobian_free();
    check("log-fitted q in a box [0, 1]: k at 0.7", rc == 0 && info >= 1 && info <= 4 && out[1] <= 1.0,
          fabs(out[0] - 0.7) / 0.7, 1e-6);
}

/* A LogNormal-like row on q (ln q, loc ln 1e-6) asks for Gauss-Newton steps of -13 q and more: q
 * <= 0 is infeasible under the logarithm. An infeasible trial point has every residual at one
 * value P (norm sqrt(m) P), at least 1e5; with large residuals P = 1e3 max|r| of the start,
 * kept across chunks. */
static void test_prior_infeasible_value(void) {
    const int m = 6 + 1;
    const double loc = log(1e-6);
    for (int fail_first = 0; fail_first < 2; fail_first++) {
        set_one_prior(1, 1, loc, loc, 1.0, 1.0);
        jacobian_set_progress_fn((intptr_t)record_progress);
        prog_n = 0;
        kq_fail = fail_first;
        int rc = init_kq(1.5, 0.5, 0, 1.0, 6, 1);
        if (fail_first) {
            kq_fail = 0;
            jacobian_set_progress_fn(0);
            check_rc("prior: a failed start solve -> -9", rc == -9, rc);
            continue;
        }
        int info = rc == 0 ? run(jacobian_chunk) : -1;
        jacobian_free();
        jacobian_set_progress_fn(0);
        int n_infeasible = 0, all_p = 1;
        for (int i = 0; i < prog_n; i++) {
            double p = prog_norm[i] / sqrt((double)m);
            if (p >= 1e4) {
                n_infeasible++;
                if (fabs(p - 1e5) > 1e-9 * 1e5) all_p = 0;
            }
        }
        char name[64];
        snprintf(name, sizeof name, "infeasible trials at P = 1e5%s", fail_first ? " (failed first solve)" : "");
        check_rc(name, rc == 0 && info >= 1 && info <= 5 && n_infeasible > 0 && all_p, n_infeasible);
    }

    set_one_prior(1, 1, loc, loc, 1.0, 1.0);
    jacobian_set_progress_fn((intptr_t)record_progress);
    prog_n = 0;
    int rc = init_kq(1.5, 0.5, 0, 1e-3, 6, 1);
    double p_first = -1.0, p_later = -1.0;
    int chunk = 0, info = 0;
    for (; rc == 0 && chunk < 200 && (chunk == 0 || info == 5); chunk++) {
        int before = prog_n;
        info = jacobian_chunk(2);
        for (int i = before; i < prog_n; i++) {
            double p = prog_norm[i] / sqrt((double)m);
            if (p < 1e5) continue;
            /* infeasible: every residual equal, far above the current norm */
            if (p_first < 0.0) p_first = p;
            else if (chunk > 0) p_later = p;
        }
    }
    jacobian_set_progress_fn(0);
    jacobian_free();
    check("P kept across chunks", rc == 0 && p_first > 1e5 && p_later > 0.0,
          fabs(p_later - p_first) / p_first, 0.0);
}

/* From q = 1e-40 on a log-fitted column (x = ln q = -92) a Normal prior on q itself (identity
 * transform) asks for a step of ~1e43 in x. lmder's first trust region (factor 10 times |x|)
 * reaches x ~ +830, where exp(x) overflows: such trial points are infeasible and rejected (every
 * residual P, never NaN), and the fit still reaches q = 5. */
static void test_prior_huge_log_step(void) {
    set_one_prior(1, 0, 5.0, 5.0, 1e-3, 1.0);
    jacobian_set_progress_fn((intptr_t)record_progress);
    prog_n = 0;
    kq_fail = 0;
    int rc = init_kq(0.7, 1e-40, 1, 1.0, 6, 1);
    int info = rc == 0 ? run(jacobian_chunk) : -1;
    double out[2];
    jacobian_get_params(out);
    jacobian_set_progress_fn(0);
    jacobian_free();
    int n_infeasible = 0, finite = 1;
    for (int i = 0; i < prog_n; i++) {
        if (!isfinite(prog_norm[i])) finite = 0;
        /* m = 7 rows all at P >= 1e5 */
        if (prog_norm[i] >= 1e5 * sqrt(7.0) * (1 - 1e-12)) n_infeasible++;
    }
    check_rc("huge log-space trial steps are rejected", rc == 0 && n_infeasible > 0 && finite, n_infeasible);
    check("  ... and the fit reaches the prior's loc", rc == 0 && info >= 1 && info <= 4, fabs(out[1] - 5.0) / 5.0,
          1e-6);
}

/* Prior rows count towards m >= n; the pending table goes with the next init, valid or not */
static void test_prior_table_lifecycle(void) {
    set_one_prior(1, 0, 1.0, 1.0, 1.0, 1.0);
    int rc = init_kq(1.5, 1.0, 0, 1.0, 1, 0);
    jacobian_free();
    check_rc("1 data row + 1 prior row fit 2 parameters", rc == 0, rc);
    rc = init_kq(1.5, 1.0, 0, 1.0, 1, 0);
    jacobian_free();
    check_rc("  ... the next init has no priors (-7)", rc == -7, rc);
    set_one_prior(2, 0, 1.0, 1.0, 1.0, 1.0);
    rc = init_kq(1.5, 1.0, 0, 1.0, 6, 0);
    jacobian_free();
    check_rc("prior on a column past n_theta -> -8", rc == -8, rc);
    rc = init_kq(1.5, 1.0, 0, 1.0, 6, 0);
    jacobian_free();
    check_rc("  ... and the invalid table is gone", rc == 0, rc);
    set_one_prior(1, 0, 2.0, 1.0, 1.0, 1.0);
    rc = init_kq(1.5, 1.0, 0, 1.0, 6, 0);
    jacobian_free();
    check_rc("prior with lo > hi -> -8", rc == -8, rc);
    set_one_prior(1, 0, 0.0, 1.0, 0.0, 1.0);
    rc = init_kq(1.5, 2.0, 0, 1.0, 6, 0);
    jacobian_free();
    check_rc("start outside a hard box -> -2", rc == -2, rc);
    set_one_prior(1, 0, 0.0, 1.0, 0.0, 1.0);
    rc = init_kq(1.5, 1.0, 0, 1.0, 6, 0);
    jacobian_free();
    check_rc("start on the edge of a hard box is fine", rc == 0, rc);
    set_one_prior(1, 1, 0.0, 0.0, 1.0, 1.0);
    rc = init_kq(1.5, -1.0, 0, 1.0, 6, 0);
    jacobian_free();
    check_rc("ln prior of a negative start -> -2", rc == -2, rc);
}

static void test_steady_state(int solver, const char *name) {
    /* Steady state of A (target 0) and B (target 1) for kf = 2, kr = 1 */
    double y0[2] = {1.0, 0.0}, pars[2] = {1.0, 2.0}, scale[2] = {1.0, 1.0};
    double data_t[1] = {0.0}, data[2] = {1.0 / 3.0, 2.0 / 3.0}, seg_t_end[1] = {0.0};
    int theta[2] = {0, 1}, logf[2] = {1, 1}, kind[2] = {TARGET_STATE, TARGET_STATE}, idx[2] = {0, 1};
    int exp_kind[1] = {EXP_STEADY_STATE}, n_seg[1] = {1}, n_pts[1] = {1};
    jacobian_set_plain_fn((intptr_t)isomer);
    jacobian_set_augmented_fn((intptr_t)isomer_aug);
    int rc = jacobian_init(2, y0, 2, pars, 2, theta, logf, 2, kind, idx, scale, 0, NULL, 1, exp_kind,
                           n_seg, n_pts, 1, seg_t_end, NULL, 1, data_t, data, 0, solver,
                           1e-10, 1e-12, 1e-10, 1e6, -1.0, 0);
    int info = rc == 0 ? run(jacobian_chunk) : -1;
    double out[2];
    jacobian_get_params(out);
    char label[96];
    /* Only the ratio kf / kr is identifiable from a steady state */
    snprintf(label, sizeof label, "%s (ratio)", name);
    check(label, rc == 0 && info >= 1 && info <= 4, fabs(out[0] / out[1] - 2.0) / 2.0, 1e-6);
    snprintf(label, sizeof label, "%s (residual)", name);
    check(label, rc == 0, jacobian_get_residual_norm(), 1e-8);
    jacobian_free();
}

/* The Jacobian of the residuals of x' = -k x (x0 = 2, 6 points) at k = 1.5, log-fitted:
 * dr_j / d ln k = -k t_j x0 e^(-k t_j). With SOLVER_CVODE_* the sensitivities come from
 * CVODES' corrector (run_cvode_sens), with the others from the augmented system. Relative to
 * the largest entry. */
static void test_jacobian_vs_closed_form(int solver, const char *name) {
    const double k = 1.5;
    double t[6], data[6], y0[1] = {2.0}, pars[1] = {k}, scale[1] = {1.0}, seg_t_end[1] = {3.0};
    for (int j = 0; j < 6; j++) {
        t[j] = 0.5 * (j + 1);
        data[j] = 2.0 * exp(-0.7 * t[j]);
    }
    int theta[1] = {0}, logf[1] = {1}, kind[1] = {TARGET_STATE}, idx[1] = {0};
    int exp_kind[1] = {EXP_TIME_COURSE}, n_seg[1] = {1}, n_pts[1] = {6};
    jacobian_set_plain_fn((intptr_t)decay);
    jacobian_set_augmented_fn((intptr_t)decay_aug);
    int rc = jacobian_init(1, y0, 1, pars, 1, theta, logf, 1, kind, idx, scale, 0, NULL, 1, exp_kind,
                           n_seg, n_pts, 1, seg_t_end, NULL, 6, t, data, 0, solver, 1e-10, 1e-12, 1e-10,
                           1e6, -1.0, 0);
    double J[6], err = 0.0, big = 0.0;
    if (rc == 0) rc = jacobian_get_jacobian(J);
    for (int j = 0; j < 6; j++) {
        double ref = -k * t[j] * 2.0 * exp(-k * t[j]);
        if (fabs(ref) > big) big = fabs(ref);
        if (fabs(J[j] - ref) > err) err = fabs(J[j] - ref);
    }
    check(name, rc == 0, err / big, 1e-7);
    jacobian_free();
}

int main(void) {
    test_time_course("lmder radau5 time course (linear)", 1, SOLVER_RADAU5, 0);
    test_time_course("lmder radau5 time course (log)", 1, SOLVER_RADAU5, 1);
    test_time_course("lmder lsoda time course (log)", 1, SOLVER_LSODA, 1);
    test_time_course("lmdif radau5 time course (log)", 0, SOLVER_RADAU5, 1);
    test_time_course("lmdif lsoda time course (log)", 0, SOLVER_LSODA, 1);
    test_time_course("lmder cvode bdf time course (log)", 1, SOLVER_CVODE_BDF, 1);
    test_time_course("lmder cvode adams time course (linear)", 1, SOLVER_CVODE_ADAMS, 0);
    test_time_course("lmdif cvode bdf time course (log)", 0, SOLVER_CVODE_BDF, 1);
    test_steady_state(SOLVER_RADAU5, "lmder steady state");
    test_steady_state(SOLVER_CVODE_BDF, "lmder cvode bdf steady state");
    test_steady_state(SOLVER_CVODE_ADAMS, "lmder cvode adams steady state");
    test_jacobian_vs_closed_form(SOLVER_RADAU5, "jacobian = closed form, radau5 (augmented)");
    test_jacobian_vs_closed_form(SOLVER_CVODE_BDF, "jacobian = closed form, cvode bdf (CVODES)");
    test_jacobian_vs_closed_form(SOLVER_CVODE_ADAMS, "jacobian = closed form, cvode adams (CVODES)");
    test_cancel();
    test_rejected_steps(0);
    test_rejected_steps(1);
    test_rejection_cap();
    test_prior_jacobian();
    test_prior_hard_box();
    test_prior_infeasible_value();
    test_prior_table_lifecycle();
    test_prior_huge_log_step();
    test_vjp_time_course("adjoint vjp radau5 time course", SOLVER_RADAU5);
    test_vjp_time_course("adjoint vjp lsoda time course", SOLVER_LSODA);
    test_vjp_time_course("adjoint vjp dopri5 time course", SOLVER_DOPRI5);
    test_vjp_steady_state();
    test_vjp_protocol();
    test_vjp_solve_failure();
    test_adam();
    test_init_validation();
    test_small_budget();
    test_zero_residual_start();
    test_nonfinite_residual();
    test_adam_nonfinite();
    test_vjp_sundials_lotka_volterra(SOLVER_RADAU5, "adjoint vjp radau5 = CVODES LV ASA");
    test_vjp_sundials_lotka_volterra(SOLVER_LSODA, "adjoint vjp lsoda = CVODES LV ASA");
    test_vjp_steady_state_linear();
    test_vjp_falling_mass(SOLVER_RADAU5, "adjoint vjp falling mass radau5");
    test_vjp_falling_mass(SOLVER_DOP853, "adjoint vjp falling mass dop853");
    printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
