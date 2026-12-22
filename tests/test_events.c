/* Events (c/events.c, and the op tree's INTEGRATE / STEADY with them) against the vectors in
 * tests/conformance/events. The models are built from the vectors' expressions, interpreted at
 * every call: no model needs C code of its own. Their gradients are complex steps (exact). Build and run with `make test`. */
#include <complex.h>
#include <ctype.h>
#include <dirent.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "events.h"
#include "interrupt.h"
#include "json_min.h"
#include "op_tree.h"
#include "solver_common.h"

static int failures = 0;

#define FAIL(...)        \
  do {                   \
    printf("FAIL ");     \
    printf(__VA_ARGS__); \
    printf("\n");        \
    failures++;          \
  } while (0)

/* ------------------------------------------------------------------ */
/* The model of the current vector                                     */
/* ------------------------------------------------------------------ */
#define MAX_V 8
#define MAX_E 8
#define MAX_R 16
#define MAX_A 32

static struct {
  int n_y, n_pars;
  const char *vars[MAX_V], *pars[MAX_V], *rhs[MAX_V];
  int flags[MAX_E], root_event[MAX_R], root_flags[MAX_R], assign_start[MAX_E + 1], target[MAX_A];
  const char *trigger[MAX_E], *condition[MAX_E], *delay[MAX_E], *priority[MAX_E];
  const char *root[MAX_R], *assign[MAX_A];
  int dir_par[MAX_V], reads_start[MAX_E + 1], reads[MAX_E * 2 * MAX_V];
  double link[MAX_V * MAX_V];
  OtEvents ev;
  OtModel model;
} g;

/* expr := and ('or' and)*;  and := cmp ('and' cmp)*;  cmp := sum (op sum)? */
typedef double complex Num;
#define STEP 1e-30
typedef struct {
  const char *s;
  double t;
  const double *y, *p;
  int seed; /* input with an imaginary step: y, then p, then the time; -1: none */
} Expr;

static Num e_or(Expr *e);

static void skip(Expr *e) {
  while (isspace((unsigned char)*e->s)) e->s++;
}
static int eat(Expr *e, const char *tok) {
  skip(e);
  const size_t n = strlen(tok);
  if (strncmp(e->s, tok, n) != 0) return 0;
  if (isalpha((unsigned char)tok[0]) && (isalnum((unsigned char)e->s[n]) || e->s[n] == '_')) return 0;
  e->s += n;
  return 1;
}
static Num e_atom(Expr *e) {
  skip(e);
  if (eat(e, "-")) return -e_atom(e);
  if (eat(e, "(")) {
    const Num v = e_or(e);
    eat(e, ")");
    return v;
  }
  if (isdigit((unsigned char)*e->s) || *e->s == '.') {
    char *end;
    const double v = strtod(e->s, &end);
    e->s = end;
    return v;
  }
  const int is_min = eat(e, "min");
  if (is_min || eat(e, "max")) {
    eat(e, "(");
    const Num a = e_or(e);
    eat(e, ",");
    const Num b = e_or(e);
    eat(e, ")");
    return (creal(a) < creal(b)) == is_min ? a : b;
  }
  if (eat(e, "time")) return e->t + (e->seed == g.n_y + g.n_pars ? STEP * I : 0);
  for (int i = 0; i < g.n_y; i++)
    if (eat(e, g.vars[i])) return e->y[i] + (e->seed == i ? STEP * I : 0);
  for (int i = 0; i < g.n_pars; i++)
    if (eat(e, g.pars[i])) return e->p[i] + (e->seed == g.n_y + i ? STEP * I : 0);
  fprintf(stderr, "bad expression at '%s'\n", e->s);
  exit(2);
}
static Num e_product(Expr *e) {
  Num v = e_atom(e);
  for (;;) {
    if (eat(e, "*")) v *= e_atom(e);
    else if (eat(e, "/")) v /= e_atom(e);
    else return v;
  }
}
static Num e_sum(Expr *e) {
  Num v = e_product(e);
  for (;;) {
    if (eat(e, "+")) v += e_product(e);
    else if (eat(e, "-")) v -= e_product(e);
    else return v;
  }
}
static Num e_cmp(Expr *e) {
  const Num v = e_sum(e);
  if (eat(e, "<=")) return creal(v) <= creal(e_sum(e));
  if (eat(e, ">=")) return creal(v) >= creal(e_sum(e));
  if (eat(e, "<")) return creal(v) < creal(e_sum(e));
  if (eat(e, ">")) return creal(v) > creal(e_sum(e));
  return v;
}
static Num e_and(Expr *e) {
  Num v = e_cmp(e);
  while (eat(e, "and")) {
    const Num b = e_cmp(e);
    v = v != 0 && b != 0;
  }
  return v;
}
static Num e_or(Expr *e) {
  Num v = e_and(e);
  while (eat(e, "or")) {
    const Num b = e_and(e);
    v = v != 0 || b != 0;
  }
  return v;
}

static void eval_all(const char *const *src, int n, double t, const double *y, double *out,
                     const double *p) {
  for (int i = 0; i < n; i++) {
    Expr e = {src[i], t, y, p, -1};
    out[i] = src[i] ? creal(e_or(&e)) : 0.0;
  }
}
/* The derivatives of every expression by the inputs from..to, stride apart in out. */
static void grad_all(const char *const *src, int n, double t, const double *y, double *out,
                     const double *p, int from, int to) {
  for (int i = 0; i < n; i++)
    for (int k = from; k < to; k++) {
      Expr e = {src[i], t, y, p, k};
      out[i * (to - from) + k - from] = src[i] ? cimag(e_or(&e)) / STEP : 0.0;
    }
}
#define MODEL_FN(name, list, count)                                          \
  static void name(int n, double t, double *y, double *out, double *p) {     \
    (void)n;                                                                 \
    eval_all(list, count, t, y, out, p);                                     \
  }                                                                          \
  __attribute__((unused)) static void name##_g(int n, double t, double *y, double *out, double *p) { \
    (void)n;                                                                 \
    grad_all(list, count, t, y, out, p, 0, g.n_y + g.n_pars);                \
  }                                                                          \
  __attribute__((unused)) static void name##_t(int n, double t, double *y, double *out, double *p) { \
    (void)n;                                                                 \
    grad_all(list, count, t, y, out, p, g.n_y + g.n_pars, g.n_y + g.n_pars + 1); \
  }
MODEL_FN(f_rhs, g.rhs, g.n_y)
MODEL_FN(f_root, g.root, g.ev.n_roots)
MODEL_FN(f_trigger, g.trigger, g.ev.n_events)
MODEL_FN(f_condition, g.condition, g.ev.n_events)
MODEL_FN(f_delay, g.delay, g.ev.n_events)
MODEL_FN(f_priority, g.priority, g.ev.n_events)
MODEL_FN(f_assign, g.assign, g.assign_start[g.ev.n_events])

/* z = [x, a direction per parameter, state directions] */
static void f_aug(int n, double t, double *z, double *f, double *p) {
  const int ny = g.n_y, w = ny + g.n_pars;
  double J[MAX_V * 2 * MAX_V];
  f_rhs(ny, t, z, f, p);
  f_rhs_g(ny, t, z, J, p);
  for (int d = 1; d < n / ny; d++)
    for (int i = 0; i < ny; i++) {
      double v = d <= g.n_pars ? J[i * w + ny + d - 1] : 0.0;
      for (int j = 0; j < ny; j++) v += J[i * w + j] * z[d * ny + j];
      f[d * ny + i] = v;
    }
}
static void f_jac(int n, double t, double *y, double *out, double *p) {
  double J[MAX_V * 2 * MAX_V];
  f_rhs_g(n, t, y, J, p);
  for (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++) out[j * n + i] = J[i * (n + g.n_pars) + j];
}

static void f_vjp(int n, double t, double *y, double *lam, double *p, double *dlam, double *dtheta) {
  double J[MAX_V * 2 * MAX_V];
  f_rhs_g(n, t, y, J, p);
  for (int k = 0; k < n + g.n_pars; k++) {
    double v = 0.0;
    for (int i = 0; i < n; i++) v -= lam[i] * J[i * (n + g.n_pars) + k];
    *(k < n ? &dlam[k] : &dtheta[k - n]) = v;
  }
}
/* The derived values: the parameters in force, then time * the first variable. */
static void f_derived(int n, double t, double *y, double *out, double *p) {
  (void)n;
  memcpy(out, p, (size_t)g.n_pars * sizeof(double));
  out[g.n_pars] = t * y[0];
}
static void f_derived_g(int n, double t, double *y, double *out, double *p) {
  (void)y, (void)p;
  const int w = n + g.n_pars;
  memset(out, 0, (size_t)(w * (g.n_pars + 1)) * sizeof(double));
  for (int q = 0; q < g.n_pars; q++) out[q * w + n + q] = 1.0;
  out[g.n_pars * w] = t;
}
static void f_derived_t(int n, double t, double *y, double *out, double *p) {
  (void)n, (void)t, (void)p;
  memset(out, 0, (size_t)g.n_pars * sizeof(double));
  out[g.n_pars] = y[0];
}

static int slot(const char *name) {
  for (int i = 0; i < g.n_y; i++)
    if (strcmp(g.vars[i], name) == 0) return i;
  for (int i = 0; i < g.n_pars; i++)
    if (strcmp(g.pars[i], name) == 0) return g.n_y + i;
  fprintf(stderr, "unknown name %s\n", name);
  exit(2);
}

/* Whether an expression has the name. */
static int names(const char *expr, const char *name) {
  const size_t n = strlen(name);
  for (const char *c = expr; c && (c = strstr(c, name)); c++) {
    const int before = c > expr && (isalnum((unsigned char)c[-1]) || c[-1] == '_');
    if (!before && !isalnum((unsigned char)c[n]) && c[n] != '_') return 1;
  }
  return 0;
}

static void build_model(const JVal *def, double *x, double *p) {
  memset(&g, 0, sizeof g);
  const JVal *v = jget(def, "variables"), *q = jget(def, "parameters"), *ev = jget(def, "events");
  if (v->n > MAX_V || q->n > MAX_V || ev->n > MAX_E) exit(2);
  g.n_y = v->n, g.n_pars = q->n;
  for (int i = 0; i < v->n; i++) {
    g.vars[i] = v->keys[i];
    g.rhs[i] = jstr(jget(v->vals[i], "rhs"));
    x[i] = jnum(jget(v->vals[i], "initial"), 0);
  }
  for (int i = 0; i < q->n; i++) {
    g.pars[i] = q->keys[i];
    p[i] = q->vals[i]->num;
  }
  int nr = 0, na = 0;
  for (int e = 0; e < ev->n; e++) {
    const JVal *d = ev->vals[e], *roots = jget(d, "roots"), *as = jget(d, "assign");
    const char *dir = jstr(jget(d, "direction"));
    g.trigger[e] = jstr(jget(d, "trigger"));
    g.condition[e] = jstr(jget(d, "condition"));
    g.delay[e] = jstr(jget(d, "delay"));
    g.priority[e] = jstr(jget(d, "priority"));
    g.flags[e] = (strcmp(dir, "falling") ? OT_EV_RISING : 0) |
                 (strcmp(dir, "rising") ? OT_EV_FALLING : 0) |
                 (jnum(jget(d, "once"), 0) ? OT_EV_ONCE : 0) |
                 (jnum(jget(d, "initial"), 0) ? OT_EV_INITIAL : 0) |
                 (jnum(jget(d, "persistent"), 1) ? 0 : OT_EV_NOT_PERSISTENT) |
                 (strcmp(jstr(jget(d, "values_at")), "execution") ? 0 : OT_EV_AT_EXECUTION) |
                 (g.priority[e] ? OT_EV_PRIORITY : 0) | (g.delay[e] ? OT_EV_DELAYED : 0);
    for (int r = 0; r < roots->n; r++, nr++) {
      const char *kind = jstr(jget(roots->vals[r], "kind"));
      g.root[nr] = jstr(jget(roots->vals[r], "expr"));
      g.root_event[nr] = e;
      g.root_flags[nr] = strcmp(kind, "time") == 0   ? OT_ROOT_TIME
                         : strcmp(kind, "step") == 0 ? OT_ROOT_STEP
                                                     : 0;
    }
    g.assign_start[e] = na;
    for (int k = 0; k < as->n; k++, na++) {
      g.target[na] = slot(as->keys[k]);
      g.assign[na] = as->vals[k]->str;
    }
  }
  g.assign_start[ev->n] = na;
  /* an event reads what its expressions name */
  int n_reads = 0;
  for (int e = 0; e < ev->n; e++) {
    g.reads_start[e] = n_reads;
    for (int i = 0; i < g.n_y + g.n_pars; i++) {
      const char *name = i < g.n_y ? g.vars[i] : g.pars[i - g.n_y];
      int found = names(g.trigger[e], name) || names(g.delay[e], name);
      for (int k = g.assign_start[e]; k < g.assign_start[e + 1]; k++) found |= names(g.assign[k], name);
      if (found) g.reads[n_reads++] = i;
    }
  }
  g.reads_start[ev->n] = n_reads;
  g.ev = (OtEvents){.n_events = ev->n, .flags = g.flags, .n_roots = nr,
                    .root_event = g.root_event, .root_flags = g.root_flags, .root = {f_root, f_root_g}, .root_dt = f_root_t,
                    .trigger = {f_trigger, f_trigger_g}, .trigger_dt = f_trigger_t, .condition = f_condition,
                    .delay = {f_delay, f_delay_g}, .delay_dt = f_delay_t, .priority = f_priority,
                    .assign_start = g.assign_start, .target = g.target,
                    .assign = {f_assign, f_assign_g}, .assign_dt = f_assign_t,
                    .reads_start = g.reads_start, .reads = g.reads};
  for (int i = 0; i < g.n_pars; i++) g.dir_par[i] = i;
  const JVal *link = jget(def, "link");
  for (int l = 0; link && l < link->n; l++)
    for (int i = 0; i < g.n_y; i++) g.link[l * g.n_y + i] = link->vals[l]->vals[i]->num;
  g.model = (OtModel){.n_y = g.n_y, .n_pars = g.n_pars, .rhs = f_rhs, .jac = f_jac,
                      .aug_general = f_aug, .n_dir_p = g.n_pars, .dir_par = g.dir_par,
                      .n_link = link ? link->n : 0, .link = g.link, .events = &g.ev,
                      .vjp = f_vjp, .n_derived = g.n_pars + 1, .derived = f_derived,
                      .derived_grad = f_derived_g, .derived_dt = f_derived_t};
}

/* ------------------------------------------------------------------ */
/* The vectors                                                         */
/* ------------------------------------------------------------------ */
#define MAX_ROWS 256
typedef struct {
  int n;
  int node[MAX_ROWS];
  int op[MAX_ROWS];
  double t[MAX_ROWS], t_local[MAX_ROWS], x[MAX_ROWS][MAX_V], p[MAX_ROWS][MAX_V];
  double S[MAX_ROWS][2 * MAX_V][MAX_V], P[MAX_ROWS][2 * MAX_V][MAX_V];
  int n_wrt, status[8], has_cp[8];
  double cp_x[8][MAX_V], cp_p[8][MAX_V];
} Got;

static int on_row(void *ctx, int node, int op, double t_out, double t_local, const double *x,
                  const double *S, const double *p, const double *P) {
  Got *G = (Got *)ctx;
  if (G->n == MAX_ROWS) return -1;
  G->node[G->n] = node;
  G->t[G->n] = t_out;
  G->t_local[G->n] = t_local;
  G->op[G->n] = op;
  memcpy(G->x[G->n], x, (size_t)g.n_y * sizeof(double));
  memcpy(G->p[G->n], p, (size_t)g.n_pars * sizeof(double));
  for (int r = 0; r < G->n_wrt; r++) {
    memcpy(G->S[G->n][r], S + r * g.n_y, (size_t)g.n_y * sizeof(double));
    memcpy(G->P[G->n][r], P + r * g.n_pars, (size_t)g.n_pars * sizeof(double));
  }
  G->n++;
  return 0;
}
static int on_node(void *ctx, int node, int status, const OtState *st) {
  Got *G = (Got *)ctx;
  G->status[node] = status;
  if ((G->has_cp[node] = st != NULL)) {
    memcpy(G->cp_x[node], st->x, (size_t)g.n_y * sizeof(double));
    memcpy(G->cp_p[node], st->p, (size_t)g.n_pars * sizeof(double));
  }
  return 0;
}

static int code_of(const char *s) {
  const struct { const char *name; int code; } codes[] = {
      {"cascade", OT_EVENT_CASCADE}, {"limit", OT_EVENT_LIMIT}, {"value", OT_EVENT_VALUE},
      {"grazing", OT_EVENT_GRAZING}, {"tied", OT_EVENT_TIED},
      {"not_converged", OT_NOT_CONVERGED}, {"unsupported", OT_UNSUPPORTED}};
  for (size_t i = 0; i < sizeof codes / sizeof codes[0]; i++)
    if (strcmp(codes[i].name, s) == 0) return codes[i].code;
  fprintf(stderr, "unknown code %s\n", s);
  exit(2);
}

typedef struct {
  int parent[8], model[8], flags[8], start[8], count[8];
  int n_ops, code[64], iarg[64], darg[64], tau[64], n_i, n_d, iargs[512];
  double dargs[512];
  OtTree T;
} Wire;

static void build_wire(const JVal *nodes, const JVal *wrt, Wire *w) {
  memset(w, 0, sizeof *w);
  for (int k = 0; k < nodes->n; k++) {
    const JVal *nd = nodes->vals[k], *ops = jget(nd, "ops");
    w->parent[k] = (int)jnum(jget(nd, "parent"), -1);
    w->flags[k] = (jnum(jget(nd, "record"), 1) ? OT_NODE_RECORD : 0) |
                  (jnum(jget(nd, "checkpoint"), 0) ? OT_NODE_CHECKPOINT : 0);
    w->start[k] = w->n_ops;
    w->count[k] = ops->n;
    for (int i = 0; i < ops->n; i++) {
      const JVal *op = ops->vals[i];
      const char *kind = jstr(jget(op, "op"));
      const int o = w->n_ops++;
      int *a = w->iargs + w->n_i, na = 0, nd2 = 0;
      double *d = w->dargs + w->n_d;
      w->iarg[o] = w->n_i, w->darg[o] = w->n_d, w->tau[o] = -1;
      if (strcmp(kind, "set") == 0) {
        const JVal *cp = jget(op, "params"), *cx = jget(op, "variables");
        w->code[o] = OT_SET;
        a[na++] = -1, a[na++] = -1; /* no pre_fn / post_fn */
        a[na++] = 0, a[na++] = 0;
        a[na++] = cp->n;
        for (int q = 0; q < cp->n; q++) a[na++] = slot(cp->keys[q]) - g.n_y, d[nd2++] = cp->vals[q]->num;
        a[na++] = cx->n;
        for (int q = 0; q < cx->n; q++) a[na++] = slot(cx->keys[q]), d[nd2++] = cx->vals[q]->num;
        a[na++] = 0, a[na++] = 0;
      } else if (strcmp(kind, "integrate") == 0) {
        const JVal *grid = jget(op, "grid");
        w->code[o] = OT_INTEGRATE;
        a[na++] = grid->n;
        d[nd2++] = jnum(jget(op, "t_end"), NAN);
        for (int q = 0; q < grid->n; q++) d[nd2++] = grid->vals[q]->num;
        const JVal *tau = jget(op, "tau");
        const char *parts[] = {"start", "end", "offset"};
        if (tau && wrt) w->tau[o] = w->n_d + nd2;
        for (int k = 0; tau && wrt && k < 3; k++)
          for (int q = 0; q < wrt->n; q++) d[nd2++] = jnum(jget(jget(tau, parts[k]), wrt->vals[q]->str), 0);
      } else if (strcmp(kind, "steady") == 0) {
        w->code[o] = OT_STEADY;
        a[na++] = strcmp(jstr(jget(op, "criterion")), "windows") ? OT_SS_RHS : OT_SS_WINDOWS;
        a[na++] = 0;
        a[na++] = strcmp(jstr(jget(op, "sens")), "integrate") ? OT_SS_SENS_IFT : OT_SS_SENS_INTEGRATE;
        a[na++] = (int)jnum(jget(op, "rows"), 1), a[na++] = 0;
        d[nd2++] = jnum(jget(op, "tol"), 1e-6);
        d[nd2++] = jnum(jget(op, "t_max"), 0);
      } else if (strcmp(kind, "emit") == 0) {
        w->code[o] = OT_EMIT;
        d[nd2++] = NAN;
      } else {
        w->code[o] = strcmp(kind, "restart") == 0   ? OT_RESTART
                     : strcmp(kind, "push") == 0    ? OT_PUSH
                     : strcmp(kind, "pop") == 0     ? OT_POP
                     : strcmp(kind, "discard") == 0 ? OT_DISCARD
                                                    : -1;
      }
      w->n_i += na, w->n_d += nd2;
    }
  }
  w->T = (OtTree){.n_nodes = nodes->n, .parent = w->parent, .model = w->model, .flags = w->flags,
                  .op_start = w->start, .op_count = w->count, .n_ops = w->n_ops,
                  .op_code = w->code, .op_iarg = w->iarg, .op_darg = w->darg, .op_tau = w->tau, .n_iargs = w->n_i,
                  .iargs = w->iargs, .n_dargs = w->n_d, .dargs = w->dargs};
}

static void check_values(const char *vec, int solver, const char *where, const JVal *want,
                         const double *x, const double *p, double rtol, double atol) {
  for (int i = 0; want && i < want->n; i++) {
    const int s = slot(want->keys[i]);
    const double got = s < g.n_y ? x[s] : p[s - g.n_y], w = want->vals[i]->num;
    if (!(fabs(got - w) <= rtol * fabs(w) + atol))
      FAIL("%s [solver %d]: %s %s = %.12g, expected %.12g", vec, solver, where, want->keys[i], got, w);
  }
}

/* The same tree through a model handle and the flat entry point: equal. */
static void check_flat(const char *name, const Wire *w, const double *x, const double *p,
                       const OtOptions *opt, const Got *G) {
  const int h = ot_model_add(g.n_y, g.n_pars, (intptr_t)f_rhs, 0, 0, NULL, 0, 0, 0, NULL, 0, NULL,
                             NULL, 0, 0, 0);
  int other[4];
  if (ot_model_set_events(h, &g.ev) != 0) FAIL("%s: ot_model_set_events", name);
  /* more handles move the table: the events must stay valid */
  for (int i = 0; i < 4; i++)
    other[i] = ot_model_add(g.n_y, g.n_pars, (intptr_t)f_rhs, 0, 0, NULL, 0, 0, 0, NULL, 0, NULL,
                            NULL, 0, 0, 0);
  const OtTree *T = &w->T;
  const int rc = ot_run_tree(1, &h, T->n_nodes, T->parent, T->model, T->flags, T->op_start,
                             T->op_count, T->n_ops, T->op_code, NULL, NULL, T->op_iarg, T->op_darg,
                             T->n_iargs, T->iargs, T->n_dargs, T->dargs, x, p, NULL, NULL, NULL,
                             opt->solver_id, opt->rtol, opt->atol, 0, 0);
  int same = rc == 0 && ot_result_rows() == G->n;
  if (same) {
    static double fx[MAX_ROWS * MAX_V], fp[MAX_ROWS * MAX_V];
    int st[8];
    ot_result_get_rows(NULL, NULL, NULL, NULL, fx, fp, NULL, NULL);
    ot_result_get_status(st);
    for (int k = 0; k < T->n_nodes; k++) same &= st[k] == G->status[k];
    for (int r = 0; r < G->n; r++) {
      same &= memcmp(fx + r * g.n_y, G->x[r], (size_t)g.n_y * sizeof(double)) == 0;
      same &= memcmp(fp + r * g.n_pars, G->p[r], (size_t)g.n_pars * sizeof(double)) == 0;
    }
  }
  if (!same) FAIL("%s: the flat run differs (rc %d)", name, rc);
  if (ot_model_set_events(h, NULL) != 0 || ot_model_get(h)->events) FAIL("%s: events not removed", name);
  ot_result_free();
  for (int i = 0; i < 4; i++) ot_model_remove(other[i]);
  ot_model_remove(h);
}

static int g_recomputed;

/* The gradient of every value of every row equals its forward sensitivities; so do those of a
 * tape that keeps the solves' starts only. */
static void check_adjoint(const char *name, const Wire *w, const JVal *wrt, const OtStart *start,
                          const OtOptions *opt, const Got *G, double rtol, double atol) {
  OtTree T = w->T;
  int flags[64], fired = 0, steady = 0;
  for (int o = 0; o < T.n_ops; o++) {
    flags[o] = T.op_code[o] == OT_INTEGRATE || T.op_code[o] == OT_STEADY ? OT_FLAG_TAPE : 0;
    steady |= T.op_code[o] == OT_STEADY;
  }
  T.op_flags = flags;
  const int nd = g.model.n_derived, m = g.n_y + nd;
  for (int recompute = 0; recompute < 2; recompute++) {
    static Got A;
    memset(&A, 0, sizeof A);
    OtSink sink = {&A, on_row, on_node, NULL};
    OtTape *tape = NULL;
    int rc = ot_run_taped_held(&g.model, 1, &T, start, opt, &sink, recompute ? 0.0 : -1.0, &tape);
    if (rc != 0) {
      FAIL("%s [solver %d]: ot_run_taped returned %d", name, opt->solver_id, rc);
      return;
    }
    int same = A.n == G->n;
    for (int k = 0; k < T.n_nodes; k++) {
      fired |= A.status[k] == OT_EVENT_STEADY;
      same &= A.status[k] == G->status[k];
    }
    if (steady && fired) {
      if (ot_backward(tape, NULL, (double[2 * MAX_V]){0}, NULL) != OT_EVENT_STEADY)
        FAIL("%s [solver %d]: ot_backward through a steady state's events", name, opt->solver_id);
      ot_tape_free(tape);
      continue;
    }
    if (!same) {
      FAIL("%s [solver %d]: the taped run has %d rows, status %d", name, opt->solver_id, A.n, A.status[0]);
      ot_tape_free(tape);
      return;
    }
    const int len = ot_tape_cot_len(tape);
    if (len != A.n * m) FAIL("%s: cotangents of %d values", name, len);
    g_recomputed += recompute && ot_tape_recomputes(tape);
    double *cot = (double *)calloc((size_t)(len > 0 ? len : 1), sizeof(double));
    for (int r = 0; r < A.n && ot_tape_failed_node(tape) < 0; r++)
      for (int i = 0; i < m; i++) {
        double grad[2 * MAX_V], lam[MAX_V];
        cot[r * m + i] = 1.0;
        rc = ot_backward(tape, cot, grad, lam);
        cot[r * m + i] = 0.0;
        if (rc != 0) {
          FAIL("%s [solver %d]: ot_backward returned %d", name, opt->solver_id, rc);
          break;
        }
        for (int q = 0; q < opt->n_wrt; q++) {
          const int k = slot(wrt->vals[q]->str), time = i == m - 1;
          const double got = grad[q] + (k < g.n_y ? lam[k] : 0.0);
          double want = time ? NAN : i < g.n_y ? G->S[r][q][i] : G->P[r][q][i - g.n_y];
          if (time) {
            /* t x0 at the local time; the output offset moves t too */
            if (G->t_local[r] != G->t[r]) continue;
            want = G->t[r] * G->S[r][q][0];
            for (int o = 0; o < T.n_ops; o++)
              if (G->op[r] == o && T.op_tau[o] >= 0) want -= T.dargs[T.op_tau[o] + 2 * opt->n_wrt + q] * G->x[r][0];
          }
          if (!(fabs(got - want) <= 10 * (rtol * fabs(want) + atol)))
            FAIL("%s [solver %d%s]: row %d (t = %g) value %d d/d%s = %.12g, forward %.12g", name,
                 opt->solver_id, recompute ? ", recompute" : "", r, G->t[r], i, wrt->vals[q]->str, got, want);
        }
      }
    free(cot);
    ot_tape_free(tape);
  }
}

static void run_vector(const char *path) {
  JVal *v = jparse_file(path);
  if (!v) {
    FAIL("%s: unreadable", path);
    return;
  }
  const char *name = jstr(jget(v, "name"));
  double x0[MAX_V], p0[MAX_V];
  build_model(jget(v, "definition"), x0, p0);
  static Wire w;
  const JVal *wrt = jget(v, "wrt");
  build_wire(jget(v, "nodes"), wrt, &w);
  const double rtol = jnum(jget(v, "rtol"), 1e-6), atol = jnum(jget(v, "atol"), 1e-9);
  const JVal *exp = jget(v, "expected"), *solvers = jget(v, "solvers");
  const JVal *status = jget(exp, "status"), *codes = jget(exp, "codes"), *rows = jget(exp, "rows");
  const JVal *cps = jget(exp, "checkpoints");
  for (int si = 0; si < solvers->n; si++) {
    const int solver = (int)solvers->vals[si]->num;
    OtOptions opt = {.solver_id = solver, .rtol = jnum(jget(v, "solver_rtol"), 1e-10),
                     .atol = jnum(jget(v, "solver_atol"), 1e-12), .n_wrt = wrt ? wrt->n : 0};
    double x[MAX_V], p[MAX_V], S[2 * MAX_V * MAX_V] = {0}, P[2 * MAX_V * MAX_V] = {0};
    memcpy(x, x0, sizeof x);
    memcpy(p, p0, sizeof p);
    for (int q = 0; q < opt.n_wrt; q++) {
      const int k = slot(wrt->vals[q]->str);
      *(k < g.n_y ? &S[q * g.n_y + k] : &P[q * g.n_pars + k - g.n_y]) = 1.0;
    }
    OtState root = {.x = x, .p = p, .S = S, .P = P};
    OtStart start = {1, &root};
    static Got G;
    memset(&G, 0, sizeof G);
    G.n_wrt = opt.n_wrt;
    OtSink sink = {&G, on_row, on_node, NULL};
    const int rc = ot_run(&g.model, 1, &w.T, &start, &opt, &sink);
    if (rc != 0) {
      FAIL("%s [solver %d]: ot_run returned %d", name, solver, rc);
      continue;
    }
    for (int k = 0; k < status->n; k++) {
      char key[8];
      snprintf(key, sizeof key, "%d", k);
      const JVal *c = jget(codes, key);
      const int want = c ? code_of(c->str) : OT_OK;
      if (G.status[k] != want)
        FAIL("%s [solver %d]: node %d status %d, expected %d", name, solver, k, G.status[k], want);
    }
    if (G.n != rows->n) {
      FAIL("%s [solver %d]: %d rows, expected %d", name, solver, G.n, rows->n);
      continue;
    }
    for (int r = 0; r < rows->n; r++) {
      const JVal *row = rows->vals[r];
      char where[64];
      snprintf(where, sizeof where, "row %d (t = %g)", r, G.t[r]);
      if (G.node[r] != (int)jnum(jget(row, "node"), -1) ||
          fabs(G.t[r] - jnum(jget(row, "t"), NAN)) > 1e-12)
        FAIL("%s [solver %d]: %s is of node %d", name, solver, where, G.node[r]);
      check_values(name, solver, where, jget(row, "x"), G.x[r], G.p[r], rtol, atol);
      check_values(name, solver, where, jget(row, "p"), G.x[r], G.p[r], rtol, atol);
      for (int q = 0; q < G.n_wrt; q++) {
        const char *by = wrt->vals[q]->str;
        snprintf(where, sizeof where, "row %d (t = %g) d/d%s", r, G.t[r], by);
        check_values(name, solver, where, jget(jget(row, "S"), by), G.S[r][q], G.P[r][q], rtol, atol);
        check_values(name, solver, where, jget(jget(row, "P"), by), G.S[r][q], G.P[r][q], rtol, atol);
      }
    }
    for (int c = 0; c < cps->n; c++) {
      const int k = (int)jnum(jget(cps->vals[c], "node"), 0);
      if (!G.has_cp[k]) {
        FAIL("%s [solver %d]: no checkpoint", name, solver);
        continue;
      }
      check_values(name, solver, "checkpoint", jget(cps->vals[c], "x"), G.cp_x[k], G.cp_p[k], rtol, atol);
      check_values(name, solver, "checkpoint", jget(cps->vals[c], "p"), G.cp_x[k], G.cp_p[k], rtol, atol);
    }
    if (si == 0 && !wrt) check_flat(name, &w, x0, p0, &opt, &G);
    if (wrt && solver != 1 && solver != 2) check_adjoint(name, &w, wrt, &start, &opt, &G, rtol, atol);
  }
  jfree(v);
}

/* ------------------------------------------------------------------ */
/* A single integration                                                */
/* ------------------------------------------------------------------ */
extern int run_radau5(int n, double t0, double t1, double *y, double *p, double rtol, double atol,
                      double h, int nmax);
extern int run_lsoda(int n, double t0, double t1, double *y, double *p, double rtol, double atol,
                     double h, int nmax);

static int solve_with(void *ctx, double t0, double t1, double *x, double *p) {
  init_output(0, g.n_y);
  set_model_fn_ptr(f_rhs);
  const int rc = (*(int *)ctx ? run_lsoda : run_radau5)(g.n_y, t0, t1, x, p, 1e-10, 1e-12, 0, 0);
  free_output();
  return rc;
}

/* x' = 1; at x = 1 (falling back to 0) a delayed execution is queued and k changes. */
static const char *STATE_MODEL =
    "{\"variables\":{\"x\":{\"rhs\":\"k\",\"initial\":0},\"n\":{\"rhs\":\"0\",\"initial\":0}},"
    "\"parameters\":{\"k\":1},\"events\":["
    "{\"trigger\":\"x - 1\",\"roots\":[{\"expr\":\"x - 1\",\"kind\":\"state\"}],"
    "\"condition\":\"x > 1\",\"direction\":\"rising\",\"once\":false,\"initial\":false,"
    "\"persistent\":true,\"values_at\":\"trigger\",\"priority\":null,\"delay\":null,"
    "\"assign\":{\"x\":\"0\",\"k\":\"2\"}},"
    "{\"trigger\":\"x - 0.5\",\"roots\":[{\"expr\":\"x - 0.5\",\"kind\":\"state\"}],"
    "\"condition\":\"x > 0.5\",\"direction\":\"rising\",\"once\":false,\"initial\":false,"
    "\"persistent\":true,\"values_at\":\"trigger\",\"priority\":null,\"delay\":\"0.3\","
    "\"assign\":{\"n\":\"n + 1\"}}]}";

static JVal *parse_text(const char *s) {
  const char *q = s;
  return jparse_value(&q);
}

/* One integration equals the same one split in pieces, whose state goes through doubles. */
static void test_state_round_trip(void) {
  JVal *def = parse_text(STATE_MODEL);
  double x0[MAX_V], p[MAX_V];
  build_model(def, x0, p);
  for (int lsoda = 0; lsoda < 2; lsoda++) {
    double xa[2] = {x0[0], x0[1]}, xb[2] = {x0[0], x0[1]};
    OtEventState *a = ot_event_state_new(&g.model, 0), *b = ot_event_state_new(&g.model, 0);
    int rc = ot_integrate_events(&g.model, a, solve_with, &lsoda, 1e-10, 0, 3, xa, p, 0, NULL, NULL, NULL);
    const double cuts[] = {0.0, 0.6, 0.6, 1.0, 1.4, 3.0};
    for (int i = 0; i < 5 && rc == 0; i++) {
      rc = ot_integrate_events(&g.model, b, solve_with, &lsoda, 1e-10, cuts[i], cuts[i + 1], xb, p, 0,
                               NULL, NULL, NULL);
      double buf[64];
      const int len = ot_event_state_get(b, NULL);
      if (ot_event_state_get(b, buf) != len || len > 64) FAIL("event state length");
      ot_event_state_free(b);
      b = ot_event_state_new(&g.model, 0);
      if (ot_event_state_set(b, buf, len - 1) != -1) FAIL("event state accepts a short buffer");
      if (ot_event_state_set(b, buf, len) != 0) FAIL("event state set");
    }
    /* k = 2 from t = 1 on: x passes 1 at 1.5, 2, 2.5 and 3 */
    double eff[1];
    ot_event_state_params(a, p, eff);
    if (rc != 0 || fabs(xa[0] - xb[0]) > 1e-8 || xa[1] != xb[1] || p[0] != 1.0 || eff[0] != 2.0)
      FAIL("split integration (rc %d): x %.12g / %.12g, n %g / %g, k %g", rc, xa[0], xb[0], xa[1],
           xb[1], eff[0]);
    ot_event_state_free(a);
    ot_event_state_free(b);
  }
  jfree(def);
}

/* `both`: a grid time on an event keeps the state before it, a row after it follows; every-step
 * recording has both sides too. */
static void test_both_rows(void) {
  JVal *def = parse_text(STATE_MODEL);
  double x[MAX_V], p[MAX_V];
  build_model(def, x, p);
  int lsoda = 0;
  OtEventState *st = ot_event_state_new(&g.model, 0);
  OtEventRows rows = {0};
  rows.both = 1;
  const double grid[] = {0.25, 0.75, 1.2};
  int rc = ot_integrate_events(&g.model, st, solve_with, &lsoda, 1e-10, 0, 1.2, x, p, 3, grid, &rows, NULL);
  /* 0.25, 0.75, (0.8: n), (1: x, k), 1.2 */
  const double t[] = {0.25, 0.75, 0.8, 1.0, 1.2}, want[] = {0.25, 0.75, 0.8, 0.0, 0.4};
  int ok = rc == 0 && rows.n == 5;
  for (int r = 0; ok && r < 5; r++)
    ok = fabs(rows.t[r] - t[r]) < 1e-8 && fabs(rows.x[2 * r] - want[r]) < 1e-8 &&
         rows.p[rows.snap[r]] == (r < 3 ? 1.0 : 2.0);
  if (!ok) FAIL("both rows (rc %d, %d rows)", rc, rows.n);
  ot_event_rows_free(&rows);

  /* a grid time a hair before the event (rounding): the state after it has that time too */
  build_model(def, x, p);
  ot_event_state_clear(st);
  rows.both = 1;
  const double near[] = {1.0 - 5e-11, 1.2};
  rc = ot_integrate_events(&g.model, st, solve_with, &lsoda, 1e-10, 0, 1.2, x, p, 2, near, &rows, NULL);
  if (rc != 0 || rows.n != 4 || rows.t[1] != near[0] || rows.t[2] != near[0] ||
      fabs(rows.x[2] - 1.0) > 1e-8 || fabs(rows.x[4]) > 1e-8)
    FAIL("a grid time just before an event (rc %d, %d rows)", rc, rows.n);
  ot_event_rows_free(&rows);

  build_model(def, x, p);
  ot_event_state_clear(st);
  rc = ot_integrate_events(&g.model, st, solve_with, &lsoda, 1e-10, 0, 1.2, x, p, -1, NULL, &rows, NULL);
  int jumps = 0;
  for (int r = 1; r < rows.n; r++) {
    if (rows.t[r] < rows.t[r - 1]) FAIL("every step: times decrease");
    jumps += rows.t[r] == rows.t[r - 1];
  }
  /* the event at 1 and the delayed one at 0.8; the queueing at 0.5 is one row */
  if (rc != 0 || jumps != 2 || rows.t[0] != 0.0 || rows.t[rows.n - 1] != 1.2)
    FAIL("every step (rc %d): %d jumps in %d rows", rc, jumps, rows.n);
  ot_event_rows_free(&rows);
  ot_event_state_free(st);
  jfree(def);
}

/* The flag set inside the event loop, and before it, ends the run as interrupted, not as an
 * event stop. */
static int g_calls;
static void f_condition_interrupts(int n, double t, double *y, double *out, double *p) {
  f_condition(n, t, y, out, p);
  if (++g_calls == 3) mxs_interrupt = 1;
}
static void test_interrupt(void) {
  JVal *def = parse_text(STATE_MODEL);
  double x[MAX_V], p[MAX_V];
  for (int lsoda = 0; lsoda < 2; lsoda++) {
    build_model(def, x, p);
    g.ev.condition = f_condition_interrupts;
    g_calls = 0;
    OtEventState *st = ot_event_state_new(&g.model, 0);
    int rc = ot_integrate_events(&g.model, st, solve_with, &lsoda, 1e-10, 0, 3, x, p, 0, NULL, NULL, NULL);
    if (rc != MXS_INTERRUPTED) FAIL("interrupt inside the event loop: %d", rc);
    if (step_hook) FAIL("the step hook stays set");
    rc = ot_integrate_events(&g.model, st, solve_with, &lsoda, 1e-10, 0, 3, x, p, 0, NULL, NULL, NULL);
    if (rc != MXS_INTERRUPTED) FAIL("interrupted before the start: %d", rc);
    mxs_interrupt = 0;
    ot_event_state_free(st);
  }
  jfree(def);
}

/* Sensitivities need the gradients. */
static void test_unsupported(void) {
  JVal *def = parse_text(STATE_MODEL);
  double x[MAX_V], p[MAX_V];
  build_model(def, x, p);
  static Wire w;
  JVal *nodes = parse_text(
      "[{\"parent\":-1,\"ops\":[{\"op\":\"restart\"},{\"op\":\"integrate\",\"t_end\":1,\"grid\":[]}]}]");
  build_wire(nodes, NULL, &w);
  OtOptions opt = {.rtol = 1e-8, .atol = 1e-8, .n_wrt = 1};
  if (ot_check(&g.model, 1, &w.T, &opt) != 0) FAIL("sensitivities are refused");
  g.ev.root.grad = NULL;
  if (ot_check(&g.model, 1, &w.T, &opt) != OT_UNSUPPORTED) FAIL("missing gradients aren't refused");
  opt.n_wrt = 0;
  if (ot_check(&g.model, 1, &w.T, &opt) != 0) FAIL("values are refused");
  g.target[0] = g.n_y + g.n_pars;
  if (ot_check(&g.model, 1, &w.T, &opt) != OT_BAD_TREE) FAIL("a target out of range is accepted");
  jfree(nodes);
  jfree(def);
}

static int cmp(const void *a, const void *b) { return strcmp(*(char *const *)a, *(char *const *)b); }

int main(void) {
  const char *dir = "tests/conformance/events";
  DIR *d = opendir(dir);
  char *files[256];
  int n = 0;
  struct dirent *e;
  while (d && (e = readdir(d)) && n < 256) {
    const size_t len = strlen(e->d_name);
    if (len > 5 && strcmp(e->d_name + len - 5, ".json") == 0) {
      files[n] = (char *)malloc(strlen(dir) + len + 2);
      sprintf(files[n++], "%s/%s", dir, e->d_name);
    }
  }
  if (d) closedir(d);
  if (n == 0) FAIL("no vectors in %s", dir);
  qsort(files, (size_t)n, sizeof files[0], cmp);
  for (int i = 0; i < n; i++) {
    run_vector(files[i]);
    free(files[i]);
  }
  if (g_recomputed == 0) FAIL("no vector exercised the recompute mode");
  test_state_round_trip();
  test_both_rows();
  test_interrupt();
  test_unsupported();
  ot_model_clear();
  printf("%s: %d vectors, %d failure(s)\n", failures ? "FAILED" : "passed", n, failures);
  return failures ? 1 : 0;
}
