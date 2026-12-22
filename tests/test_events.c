/* Events (c/events.c, and the op tree's INTEGRATE / STEADY with them) against the vectors in
 * tests/conformance/events. The models are built from the vectors' expressions, interpreted at
 * every call: no model needs C code of its own. Build and run with `make test`. */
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
  OtEvents ev;
  OtModel model;
} g;

/* expr := and ('or' and)*;  and := cmp ('and' cmp)*;  cmp := sum (op sum)? */
typedef struct {
  const char *s;
  double t;
  const double *y, *p;
} Expr;

static double e_or(Expr *e);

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
static double e_atom(Expr *e) {
  skip(e);
  if (eat(e, "-")) return -e_atom(e);
  if (eat(e, "(")) {
    const double v = e_or(e);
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
    const double a = e_or(e);
    eat(e, ",");
    const double b = e_or(e);
    eat(e, ")");
    return is_min ? fmin(a, b) : fmax(a, b);
  }
  if (eat(e, "time")) return e->t;
  for (int i = 0; i < g.n_y; i++)
    if (eat(e, g.vars[i])) return e->y[i];
  for (int i = 0; i < g.n_pars; i++)
    if (eat(e, g.pars[i])) return e->p[i];
  fprintf(stderr, "bad expression at '%s'\n", e->s);
  exit(2);
}
static double e_product(Expr *e) {
  double v = e_atom(e);
  for (;;) {
    if (eat(e, "*")) v *= e_atom(e);
    else if (eat(e, "/")) v /= e_atom(e);
    else return v;
  }
}
static double e_sum(Expr *e) {
  double v = e_product(e);
  for (;;) {
    if (eat(e, "+")) v += e_product(e);
    else if (eat(e, "-")) v -= e_product(e);
    else return v;
  }
}
static double e_cmp(Expr *e) {
  const double v = e_sum(e);
  if (eat(e, "<=")) return v <= e_sum(e);
  if (eat(e, ">=")) return v >= e_sum(e);
  if (eat(e, "<")) return v < e_sum(e);
  if (eat(e, ">")) return v > e_sum(e);
  return v;
}
static double e_and(Expr *e) {
  double v = e_cmp(e);
  while (eat(e, "and")) {
    const double b = e_cmp(e);
    v = v != 0 && b != 0;
  }
  return v;
}
static double e_or(Expr *e) {
  double v = e_and(e);
  while (eat(e, "or")) {
    const double b = e_and(e);
    v = v != 0 || b != 0;
  }
  return v;
}

static void eval_all(const char *const *src, int n, double t, const double *y, double *out,
                     const double *p) {
  for (int i = 0; i < n; i++) {
    Expr e = {src[i], t, y, p};
    out[i] = src[i] ? e_or(&e) : 0.0;
  }
}
#define MODEL_FN(name, list, count)                                          \
  static void name(int n, double t, double *y, double *out, double *p) {     \
    (void)n;                                                                 \
    eval_all(list, count, t, y, out, p);                                     \
  }
MODEL_FN(f_rhs, g.rhs, g.n_y)
MODEL_FN(f_root, g.root, g.ev.n_roots)
MODEL_FN(f_trigger, g.trigger, g.ev.n_events)
MODEL_FN(f_condition, g.condition, g.ev.n_events)
MODEL_FN(f_delay, g.delay, g.ev.n_events)
MODEL_FN(f_priority, g.priority, g.ev.n_events)
MODEL_FN(f_assign, g.assign, g.assign_start[g.ev.n_events])

static int slot(const char *name) {
  for (int i = 0; i < g.n_y; i++)
    if (strcmp(g.vars[i], name) == 0) return i;
  for (int i = 0; i < g.n_pars; i++)
    if (strcmp(g.pars[i], name) == 0) return g.n_y + i;
  fprintf(stderr, "unknown name %s\n", name);
  exit(2);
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
  g.ev = (OtEvents){.n_events = ev->n, .flags = g.flags, .n_roots = nr,
                    .root_event = g.root_event, .root_flags = g.root_flags, .root = {f_root, NULL},
                    .trigger = {f_trigger, NULL}, .condition = f_condition,
                    .delay = {f_delay, NULL}, .priority = f_priority,
                    .assign_start = g.assign_start, .target = g.target,
                    .assign = {f_assign, NULL}};
  g.model = (OtModel){.n_y = g.n_y, .n_pars = g.n_pars, .rhs = f_rhs, .events = &g.ev};
}

/* ------------------------------------------------------------------ */
/* The vectors                                                         */
/* ------------------------------------------------------------------ */
#define MAX_ROWS 256
typedef struct {
  int n;
  int node[MAX_ROWS];
  double t[MAX_ROWS], x[MAX_ROWS][MAX_V], p[MAX_ROWS][MAX_V];
  int status[8], has_cp[8];
  double cp_x[8][MAX_V], cp_p[8][MAX_V];
} Got;

static int on_row(void *ctx, int node, int op, double t_out, double t_local, const double *x,
                  const double *S, const double *p, const double *P) {
  (void)op, (void)t_local, (void)S, (void)P;
  Got *G = (Got *)ctx;
  if (G->n == MAX_ROWS) return -1;
  G->node[G->n] = node;
  G->t[G->n] = t_out;
  memcpy(G->x[G->n], x, (size_t)g.n_y * sizeof(double));
  memcpy(G->p[G->n], p, (size_t)g.n_pars * sizeof(double));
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
      {"not_converged", OT_NOT_CONVERGED}, {"unsupported", OT_UNSUPPORTED}};
  for (size_t i = 0; i < sizeof codes / sizeof codes[0]; i++)
    if (strcmp(codes[i].name, s) == 0) return codes[i].code;
  fprintf(stderr, "unknown code %s\n", s);
  exit(2);
}

typedef struct {
  int parent[8], model[8], flags[8], start[8], count[8];
  int n_ops, code[64], iarg[64], darg[64], n_i, n_d, iargs[512];
  double dargs[512];
  OtTree T;
} Wire;

static void build_wire(const JVal *nodes, Wire *w) {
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
      w->iarg[o] = w->n_i, w->darg[o] = w->n_d;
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
      } else if (strcmp(kind, "steady") == 0) {
        w->code[o] = OT_STEADY;
        a[na++] = strcmp(jstr(jget(op, "criterion")), "windows") ? OT_SS_RHS : OT_SS_WINDOWS;
        a[na++] = 0, a[na++] = OT_SS_SENS_IFT, a[na++] = (int)jnum(jget(op, "rows"), 1), a[na++] = 0;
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
                  .op_code = w->code, .op_iarg = w->iarg, .op_darg = w->darg, .n_iargs = w->n_i,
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
  build_wire(jget(v, "nodes"), &w);
  const double rtol = jnum(jget(v, "rtol"), 1e-6), atol = jnum(jget(v, "atol"), 1e-9);
  const JVal *exp = jget(v, "expected"), *solvers = jget(v, "solvers");
  const JVal *status = jget(exp, "status"), *codes = jget(exp, "codes"), *rows = jget(exp, "rows");
  const JVal *cps = jget(exp, "checkpoints");
  for (int si = 0; si < solvers->n; si++) {
    const int solver = (int)solvers->vals[si]->num;
    OtOptions opt = {.solver_id = solver, .rtol = jnum(jget(v, "solver_rtol"), 1e-10),
                     .atol = jnum(jget(v, "solver_atol"), 1e-12)};
    double x[MAX_V], p[MAX_V];
    memcpy(x, x0, sizeof x);
    memcpy(p, p0, sizeof p);
    OtState root = {.x = x, .p = p};
    OtStart start = {1, &root};
    static Got G;
    memset(&G, 0, sizeof G);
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
    if (si == 0) check_flat(name, &w, x0, p0, &opt, &G);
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
    OtEventState *a = ot_event_state_new(&g.model), *b = ot_event_state_new(&g.model);
    int rc = ot_integrate_events(&g.model, a, solve_with, &lsoda, 1e-10, 0, 3, xa, p, 0, NULL, NULL);
    const double cuts[] = {0.0, 0.6, 0.6, 1.0, 1.4, 3.0};
    for (int i = 0; i < 5 && rc == 0; i++) {
      rc = ot_integrate_events(&g.model, b, solve_with, &lsoda, 1e-10, cuts[i], cuts[i + 1], xb, p, 0,
                               NULL, NULL);
      double buf[64];
      const int len = ot_event_state_get(b, NULL);
      if (ot_event_state_get(b, buf) != len || len > 64) FAIL("event state length");
      ot_event_state_free(b);
      b = ot_event_state_new(&g.model);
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
  OtEventState *st = ot_event_state_new(&g.model);
  OtEventRows rows = {0};
  rows.both = 1;
  const double grid[] = {0.25, 0.75, 1.2};
  int rc = ot_integrate_events(&g.model, st, solve_with, &lsoda, 1e-10, 0, 1.2, x, p, 3, grid, &rows);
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
  rc = ot_integrate_events(&g.model, st, solve_with, &lsoda, 1e-10, 0, 1.2, x, p, 2, near, &rows);
  if (rc != 0 || rows.n != 4 || rows.t[1] != near[0] || rows.t[2] != near[0] ||
      fabs(rows.x[2] - 1.0) > 1e-8 || fabs(rows.x[4]) > 1e-8)
    FAIL("a grid time just before an event (rc %d, %d rows)", rc, rows.n);
  ot_event_rows_free(&rows);

  build_model(def, x, p);
  ot_event_state_clear(st);
  rc = ot_integrate_events(&g.model, st, solve_with, &lsoda, 1e-10, 0, 1.2, x, p, -1, NULL, &rows);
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
    OtEventState *st = ot_event_state_new(&g.model);
    int rc = ot_integrate_events(&g.model, st, solve_with, &lsoda, 1e-10, 0, 3, x, p, 0, NULL, NULL);
    if (rc != MXS_INTERRUPTED) FAIL("interrupt inside the event loop: %d", rc);
    if (step_hook) FAIL("the step hook stays set");
    rc = ot_integrate_events(&g.model, st, solve_with, &lsoda, 1e-10, 0, 3, x, p, 0, NULL, NULL);
    if (rc != MXS_INTERRUPTED) FAIL("interrupted before the start: %d", rc);
    mxs_interrupt = 0;
    ot_event_state_free(st);
  }
  jfree(def);
}

/* What needs derivatives is refused for a model with events. */
static void test_unsupported(void) {
  JVal *def = parse_text(STATE_MODEL);
  double x[MAX_V], p[MAX_V];
  build_model(def, x, p);
  static Wire w;
  JVal *nodes = parse_text(
      "[{\"parent\":-1,\"ops\":[{\"op\":\"restart\"},{\"op\":\"integrate\",\"t_end\":1,\"grid\":[]}]}]");
  build_wire(nodes, &w);
  OtOptions opt = {.rtol = 1e-8, .atol = 1e-8, .n_wrt = 1};
  g.model.aug_general = f_rhs;
  if (ot_check(&g.model, 1, &w.T, &opt) != OT_UNSUPPORTED) FAIL("sensitivities aren't refused");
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
  test_state_round_trip();
  test_both_rows();
  test_interrupt();
  test_unsupported();
  ot_model_clear();
  printf("%s: %d vectors, %d failure(s)\n", failures ? "FAILED" : "passed", n, failures);
  return failures ? 1 : 0;
}
