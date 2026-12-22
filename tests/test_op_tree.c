/* The op-tree executor (c/op_tree.c) against the conformance vectors in tests/conformance:
 * every vector with every solver it lists. Build and run with `make test`. */
#include <dirent.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "conformance/models.h"
#include "interrupt.h"
#include "json_min.h"
#include "op_tree.h"

static int failures = 0;

#define MAX_N 4096

/* Wire arrays built from a vector's readable ops; op_model / end_model: the model each op
 * runs in and each node ends in, as the names were resolved. */
typedef struct {
  int n_nodes, parent[64], model[64], flags[64], op_start[64], op_count[64];
  int end_model[64];
  int n_ops, op_code[MAX_N], op_iarg[MAX_N], op_darg[MAX_N], op_model[MAX_N];
  int op_flags[MAX_N], op_tau[MAX_N]; /* adjoint vectors */
  int n_iargs, iargs[MAX_N];
  int n_dargs;
  double dargs[MAX_N];
} Wire;

/* The models of a vector: `models` (name -> definition, directions), or without it the
 * vector's `model` with the top-level `directions`. */
#define MAX_MODELS 4
typedef struct {
  const char *model;
  int n_y, n_pars;
} Names;

typedef struct {
  int n;
  Names nm[MAX_MODELS];
  OtModel M[MAX_MODELS];
} Models;

static int index_of(const char *(*lookup)(const char *, int), const char *model, const char *name) {
  for (int i = 0;; i++) {
    const char *s = lookup(model, i);
    if (!s) break;
    if (strcmp(s, name) == 0) return i;
  }
  fprintf(stderr, "unknown name %s in model %s\n", name, model);
  exit(2);
}

static int var_idx(const Names *nm, const char *s) { return index_of(conformance_variable, nm->model, s); }
static int par_idx(const Names *nm, const char *s) { return index_of(conformance_parameter, nm->model, s); }

/* The index of the model called name among ms. */
static int model_idx(const Models *ms, const char *name) {
  for (int m = 0; name && m < ms->n; m++)
    if (strcmp(ms->nm[m].model, name) == 0) return m;
  fprintf(stderr, "unknown model %s\n", name ? name : "(null)");
  exit(2);
}

/* Builds every model of vector v into ms. Returns 0, or -1 for an unknown one. */
static int build_models(const JVal *v, Models *ms) {
  const JVal *models = jget(v, "models");
  ms->n = 0;
  const int n = models ? models->n : 1;
  if (n > MAX_MODELS) return -1;
  for (int m = 0; m < n; m++) {
    Names *nm = &ms->nm[ms->n];
    nm->model = models ? models->keys[m] : jstr(jget(v, "model"));
    nm->n_y = nm->n_pars = 0;
    while (conformance_variable(nm->model, nm->n_y)) nm->n_y++;
    while (conformance_parameter(nm->model, nm->n_pars)) nm->n_pars++;
    const JVal *dirs = models ? jget(models->vals[m], "directions") : jget(v, "directions");
    int dir_par[16];
    if (!nm->n_y || !dirs || dirs->n > 16) return -1;
    for (int j = 0; j < dirs->n; j++) dir_par[j] = par_idx(nm, dirs->vals[j]->str);
    if (conformance_model(nm->model, dirs->n, dir_par, &ms->M[ms->n]) != 0) return -1;
    ms->n++;
  }
  return 0;
}

static void put_list(Wire *w, const Names *nm, const JVal *list, int params) {
  const int n = list ? list->n : 0;
  w->iargs[w->n_iargs++] = n;
  for (int i = 0; i < n; i++)
    w->iargs[w->n_iargs++] = params ? par_idx(nm, list->vals[i]->str) : var_idx(nm, list->vals[i]->str);
}

static void put_keys(Wire *w, const Names *nm, const JVal *obj, int params) {
  const int n = obj ? obj->n : 0;
  w->iargs[w->n_iargs++] = n;
  for (int i = 0; i < n; i++)
    w->iargs[w->n_iargs++] = params ? par_idx(nm, obj->keys[i]) : var_idx(nm, obj->keys[i]);
}

static int fn_idx(const Names *nm, const JVal *v) {
  const char *s = jstr(v);
  return s ? index_of(conformance_fn_name, nm->model, s) : -1;
}

/* Lowers one readable op; names resolve against the model current at it (*cur), which a
 * switch moves on. */
/* The wrt names of the vector being built (an integrate's `tau` rows are laid out by them). */
static const JVal *g_wrt = NULL;

static void build_op(Wire *w, const Models *ms, int *cur, const JVal *op) {
  const char *kind = jstr(jget(op, "op"));
  const Names *nm = &ms->nm[*cur];
  const int o = w->n_ops++;
  w->op_flags[o] = 0;
  w->op_tau[o] = -1;
  w->op_model[o] = *cur;
  w->op_iarg[o] = w->n_iargs;
  w->op_darg[o] = w->n_dargs;
  if (strcmp(kind, "set") == 0) {
    w->op_code[o] = OT_SET;
    w->iargs[w->n_iargs++] = fn_idx(nm, jget(op, "pre"));
    w->iargs[w->n_iargs++] = fn_idx(nm, jget(op, "post"));
    put_list(w, nm, jget(op, "pre_params"), 1);
    put_list(w, nm, jget(op, "pre_variables"), 0);
    const JVal *cp = jget(op, "params"), *cx = jget(op, "variables");
    put_keys(w, nm, cp, 1);
    put_keys(w, nm, cx, 0);
    put_list(w, nm, jget(op, "post_params"), 1);
    put_list(w, nm, jget(op, "post_variables"), 0);
    for (int i = 0; i < cp->n; i++) w->dargs[w->n_dargs++] = cp->vals[i]->num;
    for (int i = 0; i < cx->n; i++) w->dargs[w->n_dargs++] = cx->vals[i]->num;
  } else if (strcmp(kind, "restart") == 0) {
    w->op_code[o] = OT_RESTART;
  } else if (strcmp(kind, "integrate") == 0) {
    w->op_code[o] = OT_INTEGRATE;
    const JVal *g = jget(op, "grid");
    w->iargs[w->n_iargs++] = g->n;
    w->dargs[w->n_dargs++] = jnum(jget(op, "t_end"), NAN);
    for (int i = 0; i < g->n; i++) w->dargs[w->n_dargs++] = g->vals[i]->num;
    const JVal *tau = jget(op, "tau");
    if (tau) {
      /* dτ_start / dθ, dτ_end / dθ, dO / dθ, by wrt name (missing: 0) */
      w->op_tau[o] = w->n_dargs;
      const char *rows[3] = {"start", "end", "offset"};
      for (int e = 0; e < 3; e++) {
        const JVal *d = jget(tau, rows[e]);
        for (int q = 0; q < g_wrt->n; q++)
          w->dargs[w->n_dargs++] = jnum(jget(d, g_wrt->vals[q]->str), 0.0);
      }
    }
  } else if (strcmp(kind, "steady") == 0) {
    w->op_code[o] = OT_STEADY;
    const char *c = jstr(jget(op, "criterion")), *s = jstr(jget(op, "sens"));
    w->iargs[w->n_iargs++] = strcmp(c, "windows") == 0 ? OT_SS_WINDOWS : OT_SS_RHS;
    w->iargs[w->n_iargs++] = (int)jnum(jget(op, "rel_norm"), 0);
    w->iargs[w->n_iargs++] = strcmp(s, "ift") == 0 ? OT_SS_SENS_IFT : OT_SS_SENS_INTEGRATE;
    w->iargs[w->n_iargs++] = (int)jnum(jget(op, "rows"), 1);
    w->iargs[w->n_iargs++] = (int)jnum(jget(op, "at_end"), 0);
    w->dargs[w->n_dargs++] = jnum(jget(op, "tol"), 1e-6);
    w->dargs[w->n_dargs++] = jnum(jget(op, "t_max"), 0);
  } else if (strcmp(kind, "push") == 0) {
    w->op_code[o] = OT_PUSH;
  } else if (strcmp(kind, "pop") == 0) {
    w->op_code[o] = OT_POP;
  } else if (strcmp(kind, "emit") == 0) {
    w->op_code[o] = OT_EMIT;
    w->dargs[w->n_dargs++] = jnum(jget(op, "shift"), NAN);
  } else if (strcmp(kind, "emit_state") == 0) {
    w->op_code[o] = OT_EMIT_STATE;
  } else if (strcmp(kind, "discard") == 0) {
    w->op_code[o] = OT_DISCARD;
  } else if (strcmp(kind, "switch") == 0) {
    /* iargs [target, src_x..., src_p...], dargs [defaults..., default_rows flattened] */
    w->op_code[o] = OT_SWITCH;
    const int target = model_idx(ms, jstr(jget(op, "model")));
    const JVal *sx = jget(op, "src_x"), *sp = jget(op, "src_p");
    const JVal *def = jget(op, "defaults"), *rows = jget(op, "default_rows");
    w->iargs[w->n_iargs++] = target;
    for (int i = 0; i < sx->n; i++) w->iargs[w->n_iargs++] = (int)sx->vals[i]->num;
    for (int i = 0; i < sp->n; i++) w->iargs[w->n_iargs++] = (int)sp->vals[i]->num;
    for (int i = 0; i < def->n; i++) w->dargs[w->n_dargs++] = def->vals[i]->num;
    for (int i = 0; rows && i < rows->n; i++) {
      const JVal *row = rows->vals[i];
      for (int r = 0; r < row->n; r++) w->dargs[w->n_dargs++] = row->vals[r]->num;
    }
    *cur = target;
  } else {
    fprintf(stderr, "unknown op %s\n", kind);
    exit(2);
  }
}

/* What the sink collects; each row in its op's model, each checkpoint in its node's end
 * model. */
typedef struct {
  const Models *ms;
  const int *op_model, *end_model;
  int n_wrt;
  int n_rows, row_node[1024], row_op[1024];
  double row_t[1024], row_x[1024 * 8], row_S[1024 * 64];
  int status[64];
  int has_cp[64];
  double cp_x[64][8], cp_S[64][64], cp_p[64][16], cp_P[64][128], cp_offset[64];
} Got;

static int on_row(void *ctx, int node, int op, double t_out, double t_local, const double *x,
                  const double *S, const double *p, const double *P) {
  (void)t_local, (void)p, (void)P;
  Got *g = (Got *)ctx;
  const int r = g->n_rows++, n_y = g->ms->nm[g->op_model[op]].n_y;
  g->row_node[r] = node;
  g->row_op[r] = op;
  g->row_t[r] = t_out;
  memcpy(g->row_x + r * 8, x, (size_t)n_y * sizeof(double));
  if (g->n_wrt > 0) memcpy(g->row_S + r * 64, S, (size_t)n_y * g->n_wrt * sizeof(double));
  return 0;
}

static int on_node(void *ctx, int node, int status, const OtState *st) {
  Got *g = (Got *)ctx;
  g->status[node] = status;
  g->has_cp[node] = st != NULL;
  if (st) {
    const Names *nm = &g->ms->nm[g->end_model[node]];
    memcpy(g->cp_x[node], st->x, (size_t)nm->n_y * sizeof(double));
    memcpy(g->cp_p[node], st->p, (size_t)nm->n_pars * sizeof(double));
    if (g->n_wrt > 0) {
      memcpy(g->cp_S[node], st->S, (size_t)nm->n_y * g->n_wrt * sizeof(double));
      memcpy(g->cp_P[node], st->P, (size_t)nm->n_pars * g->n_wrt * sizeof(double));
    }
    g->cp_offset[node] = st->offset;
  }
  return 0;
}

static int close_to(double a, double b, double rtol, double atol) {
  return fabs(a - b) <= rtol * fabs(b) + atol;
}

static int check(const char *what, const char *vec, int solver, double got, double want,
                 double rtol, double atol) {
  if (close_to(got, want, rtol, atol)) return 1;
  printf("FAIL %s [solver %d]: %s = %.12g, expected %.12g\n", vec, solver, what, got, want);
  failures++;
  return 0;
}

/* The column of a sensitivity by its wrt name (wrt names are model independent). */
static int wrt_col(const JVal *wrt, const char *name) {
  for (int c = 0; c < wrt->n; c++)
    if (strcmp(wrt->vals[c]->str, name) == 0) return c;
  fprintf(stderr, "unknown wrt %s\n", name);
  exit(2);
}

/* The parameter index of name in model nm, -1 if it has none. */
static int par_or_none(const Names *nm, const char *name) {
  for (int i = 0; i < nm->n_pars; i++)
    if (strcmp(conformance_parameter(nm->model, i), name) == 0) return i;
  return -1;
}

/* The vector's nodes as wire arrays; a node without `model` starts in base. */
static void build_nodes(const JVal *nodes, const Models *ms, int base, Wire *w) {
  memset(w, 0, sizeof *w);
  w->n_nodes = nodes->n;
  for (int k = 0; k < nodes->n; k++) {
    const JVal *nd = nodes->vals[k];
    const char *start_model = jstr(jget(nd, "model"));
    int cur = start_model ? model_idx(ms, start_model) : base;
    w->parent[k] = (int)jnum(jget(nd, "parent"), -1);
    w->model[k] = cur;
    w->flags[k] = (jnum(jget(nd, "record"), 1) ? OT_NODE_RECORD : 0) |
                  (jnum(jget(nd, "checkpoint"), 0) ? OT_NODE_CHECKPOINT : 0);
    const JVal *ops = jget(nd, "ops");
    w->op_start[k] = w->n_ops;
    w->op_count[k] = ops->n;
    for (int o = 0; o < ops->n; o++) build_op(w, ms, &cur, ops->vals[o]);
    w->end_model[k] = cur;
  }
}

static void run_vector(const char *path) {
  JVal *v = jparse_file(path);
  if (!v) {
    printf("FAIL %s: unreadable\n", path);
    failures++;
    return;
  }
  const char *name = jstr(jget(v, "name"));
  static Models ms;
  if (build_models(v, &ms) != 0) {
    printf("FAIL %s: unknown model\n", name);
    failures++;
    jfree(v);
    return;
  }
  const int base = model_idx(&ms, jstr(jget(v, "model")));
  const JVal *wrt = jget(v, "wrt");
  const int n_wrt = wrt->n;
  g_wrt = wrt;

  static Wire w;
  build_nodes(jget(v, "nodes"), &ms, base, &w);
  OtTree T = {w.n_nodes, w.parent, w.model, w.flags, w.op_start, w.op_count, w.n_ops,
              w.op_code, NULL, w.op_tau, w.op_iarg, w.op_darg, w.n_iargs, w.iargs, w.n_dargs,
              w.dargs};
  {
    /* ot_models_of agrees with the models the names were resolved in */
    static int om[MAX_N], em[64];
    ot_models_of(&T, ms.n, om, em);
    int same = 1;
    for (int o = 0; o < w.n_ops; o++) same &= om[o] == w.op_model[o];
    for (int k = 0; k < w.n_nodes; k++) same &= em[k] == w.end_model[k];
    if (!same) {
      printf("FAIL %s: ot_models_of differs from the vector's models\n", name);
      failures++;
    }
  }

  /* roots: the i-th root node's start model; P seeded with the wrt selection */
  const JVal *roots = jget(v, "roots");
  static double rx[16][8], rp[16][16], rS[16][64], rP[16][128];
  static int root_model[16];
  OtState states[16];
  for (int i = 0, k = 0; i < roots->n; i++, k++) {
    while (w.parent[k] >= 0) k++;
    root_model[i] = w.model[k];
    const Names *nm = &ms.nm[root_model[i]];
    const JVal *r = roots->vals[i], *x = jget(r, "x"), *p = jget(r, "p");
    for (int q = 0; q < x->n; q++) rx[i][var_idx(nm, x->keys[q])] = x->vals[q]->num;
    for (int q = 0; q < p->n; q++) rp[i][par_idx(nm, p->keys[q])] = p->vals[q]->num;
    memset(rS[i], 0, sizeof rS[i]);
    memset(rP[i], 0, sizeof rP[i]);
    for (int q = 0; q < n_wrt; q++) {
      const int j = par_or_none(nm, wrt->vals[q]->str);
      if (j >= 0) rP[i][q * nm->n_pars + j] = 1.0;
    }
    states[i] = (OtState){rx[i], rp[i], rS[i], rP[i], jnum(jget(r, "offset"), 0),
                          jnum(jget(r, "clock"), 0)};
  }
  OtStart start = {roots->n, states};

  const double rtol = jnum(jget(v, "rtol"), 1e-6), atol = jnum(jget(v, "atol"), 1e-9);
  const JVal *exp = jget(v, "expected"), *solvers = jget(v, "solvers");
  const char *want_rc = jstr(jget(exp, "rc"));
  if (want_rc && strcmp(want_rc, "bad_tree") != 0) {
    printf("FAIL %s: unknown expected rc %s\n", name, want_rc);
    failures++;
    jfree(v);
    return;
  }
  for (int si = 0; si < solvers->n; si++) {
    const int solver = (int)solvers->vals[si]->num;
    OtOptions opt = {solver, jnum(jget(v, "solver_rtol"), 1e-10),
                     jnum(jget(v, "solver_atol"), 1e-12), 0, n_wrt, 0.0};
    static Got g;
    memset(&g, 0, sizeof g);
    g.ms = &ms, g.op_model = w.op_model, g.end_model = w.end_model, g.n_wrt = n_wrt;
    OtSink sink = {&g, on_row, on_node, NULL};
    const int before = failures;
    int rc = ot_run(ms.M, ms.n, &T, &start, &opt, &sink);
    if (want_rc) {
      /* a rejected tree: no status or rows to compare */
      if (rc != OT_BAD_TREE) {
        printf("FAIL %s [solver %d]: ot_run returned %d, expected OT_BAD_TREE\n", name, solver, rc);
        failures++;
      }
    } else if (rc != 0) {
      printf("FAIL %s [solver %d]: ot_run returned %d\n", name, solver, rc);
      failures++;
      continue;
    }
    const JVal *status = jget(exp, "status");
    for (int k = 0; !want_rc && k < status->n; k++) {
      const char *s = status->vals[k]->str;
      const int ok = strcmp(s, "ok") == 0 ? g.status[k] == OT_OK
                     : strcmp(s, "skipped") == 0 ? g.status[k] == OT_SKIPPED
                                                 : g.status[k] < 0;
      if (!ok) {
        printf("FAIL %s [solver %d]: node %d status %d, expected %s\n", name, solver, k,
               g.status[k], s);
        failures++;
      }
    }
    const JVal *rows = jget(exp, "rows");
    if (!want_rc && rows->n != g.n_rows) {
      printf("FAIL %s [solver %d]: %d rows, expected %d\n", name, solver, g.n_rows, rows->n);
      failures++;
    } else if (!want_rc) {
      for (int r = 0; r < rows->n; r++) {
        /* x and S by name in the model of the op that recorded the row */
        const Names *nm = &ms.nm[w.op_model[g.row_op[r]]];
        const JVal *row = rows->vals[r], *x = jget(row, "x"), *S = jget(row, "S");
        char what[128];
        if (g.row_node[r] != (int)jnum(jget(row, "node"), -1)) {
          printf("FAIL %s [solver %d]: row %d node %d\n", name, solver, r, g.row_node[r]);
          failures++;
        }
        snprintf(what, sizeof what, "row %d t", r);
        check(what, name, solver, g.row_t[r], jnum(jget(row, "t"), NAN), 1e-12, 1e-12);
        for (int k = 0; k < x->n; k++) {
          snprintf(what, sizeof what, "row %d %s", r, x->keys[k]);
          check(what, name, solver, g.row_x[r * 8 + var_idx(nm, x->keys[k])], x->vals[k]->num,
                rtol, atol);
        }
        for (int q = 0; S && q < S->n; q++) {
          const int col = wrt_col(wrt, S->keys[q]);
          const JVal *sv = S->vals[q];
          for (int k = 0; k < sv->n; k++) {
            snprintf(what, sizeof what, "row %d d%s/d%s", r, sv->keys[k], S->keys[q]);
            check(what, name, solver, g.row_S[r * 64 + col * nm->n_y + var_idx(nm, sv->keys[k])],
                  sv->vals[k]->num, rtol, atol);
          }
        }
      }
    }
    const JVal *cps = jget(exp, "checkpoints");
    for (int c = 0; !want_rc && c < cps->n; c++) {
      const JVal *cp = cps->vals[c];
      const int k = (int)jnum(jget(cp, "node"), -1);
      const Names *nm = &ms.nm[w.end_model[k]];
      char what[128];
      if (!g.has_cp[k]) {
        printf("FAIL %s [solver %d]: no checkpoint of node %d\n", name, solver, k);
        failures++;
        continue;
      }
      const JVal *x = jget(cp, "x"), *p = jget(cp, "p"), *S = jget(cp, "S"), *P = jget(cp, "P");
      for (int i = 0; i < x->n; i++) {
        snprintf(what, sizeof what, "checkpoint %d %s", k, x->keys[i]);
        check(what, name, solver, g.cp_x[k][var_idx(nm, x->keys[i])], x->vals[i]->num, rtol, atol);
      }
      for (int i = 0; p && i < p->n; i++) {
        snprintf(what, sizeof what, "checkpoint %d param %s", k, p->keys[i]);
        check(what, name, solver, g.cp_p[k][par_idx(nm, p->keys[i])], p->vals[i]->num, rtol, atol);
      }
      for (int q = 0; S && q < S->n; q++) {
        const int col = wrt_col(wrt, S->keys[q]);
        for (int i = 0; i < S->vals[q]->n; i++) {
          snprintf(what, sizeof what, "checkpoint %d d%s/d%s", k, S->vals[q]->keys[i], S->keys[q]);
          check(what, name, solver, g.cp_S[k][col * nm->n_y + var_idx(nm, S->vals[q]->keys[i])],
                S->vals[q]->vals[i]->num, rtol, atol);
        }
      }
      for (int q = 0; P && q < P->n; q++) {
        const int col = wrt_col(wrt, P->keys[q]);
        for (int i = 0; i < P->vals[q]->n; i++) {
          snprintf(what, sizeof what, "checkpoint %d d%s/d%s", k, P->vals[q]->keys[i], P->keys[q]);
          check(what, name, solver,
                g.cp_P[k][col * nm->n_pars + par_idx(nm, P->vals[q]->keys[i])],
                P->vals[q]->vals[i]->num, rtol, atol);
        }
      }
      snprintf(what, sizeof what, "checkpoint %d offset", k);
      check(what, name, solver, g.cp_offset[k], jnum(jget(cp, "offset"), NAN), 1e-12, 1e-12);
    }
    if (si == 0) {
      /* The same tree through the flat entry point (model handles, result buffer): equal.
       * Rows have their op's model's sizes, checkpoints their node's end model's. */
      int h[MAX_MODELS];
      for (int m = 0; m < ms.n; m++) {
        const OtModel *M = &ms.M[m];
        intptr_t fns[8], grads[8];
        for (int f = 0; f < M->n_fns; f++) {
          fns[f] = (intptr_t)M->fns[f].fn;
          grads[f] = (intptr_t)M->fns[f].grad;
        }
        h[m] = ot_model_add(M->n_y, M->n_pars, (intptr_t)M->rhs, (intptr_t)M->jac, M->n_dir_p,
                            M->dir_par, (intptr_t)M->aug_direct, (intptr_t)M->aug_general,
                            M->n_link, M->link, M->n_fns, fns, grads, 0, 0, 0);
      }
      static double fx[64], fp[64], fS[64], fP[128], offs[16];
      const int wz = n_wrt > 0 ? n_wrt : 1;
      int ix = 0, ip = 0;
      for (int i = 0; i < roots->n; i++) {
        const Names *nm = &ms.nm[root_model[i]];
        memcpy(fx + ix, rx[i], (size_t)nm->n_y * sizeof(double));
        memcpy(fp + ip, rp[i], (size_t)nm->n_pars * sizeof(double));
        memcpy(fS + ix * wz, rS[i], (size_t)nm->n_y * n_wrt * sizeof(double));
        memcpy(fP + ip * wz, rP[i], (size_t)nm->n_pars * n_wrt * sizeof(double));
        offs[i] = states[i].offset;
        ix += nm->n_y;
        ip += nm->n_pars;
      }
      /* root S / P are root-major blocks of n_wrt x n_y (n_pars) */
      int rc2 = ot_run_tree(ms.n, h, w.n_nodes, w.parent, w.model, w.flags, w.op_start,
                            w.op_count, w.n_ops, w.op_code, NULL, w.op_tau, w.op_iarg, w.op_darg,
                            w.n_iargs, w.iargs, w.n_dargs, w.dargs, fx, fp, fS, fP, offs, solver,
                            opt.rtol, opt.atol, 0, n_wrt);
      int same = rc2 == rc && (want_rc || ot_result_rows() == g.n_rows);
      static int st[64], nodes2[1024], ops2[1024];
      static double t2[1024], x2[8192], S2[65536];
      if (same && !want_rc) {
        ot_result_get_rows(nodes2, ops2, t2, NULL, x2, NULL, n_wrt > 0 ? S2 : NULL, NULL);
        ot_result_get_status(st);
        size_t xo = 0, so = 0;
        for (int r = 0; r < g.n_rows && same; r++) {
          const int n_y = ms.nm[w.op_model[g.row_op[r]]].n_y;
          same = nodes2[r] == g.row_node[r] && ops2[r] == g.row_op[r] && t2[r] == g.row_t[r];
          for (int i = 0; i < n_y; i++) same &= x2[xo + i] == g.row_x[r * 8 + i];
          for (int i = 0; i < n_y * n_wrt; i++) same &= S2[so + i] == g.row_S[r * 64 + i];
          xo += (size_t)n_y;
          so += (size_t)n_y * n_wrt;
        }
        same &= ot_result_x_len() == (int)xo;
        for (int k = 0; k < w.n_nodes; k++) same &= st[k] == g.status[k];
        for (int k = 0; k < w.n_nodes && same; k++) {
          const Names *nm = &ms.nm[w.end_model[k]];
          double cx[8], cp[16], oc[2];
          const int have = ot_result_get_checkpoint(k, cx, cp, NULL, NULL, oc) == 0;
          same &= have == g.has_cp[k];
          if (have) {
            for (int i = 0; i < nm->n_y; i++) same &= cx[i] == g.cp_x[k][i];
            for (int i = 0; i < nm->n_pars; i++) same &= cp[i] == g.cp_p[k][i];
            same &= oc[0] == g.cp_offset[k];
          }
        }
      }
      ot_result_free();
      for (int m = 0; m < ms.n; m++) ot_model_remove(h[m]);
      if (!same) {
        printf("FAIL %s: ot_run_tree differs from ot_run (rc %d)\n", name, rc2);
        failures++;
      }
    }
    if (failures == before) printf("ok   %s [solver %d]\n", name, solver);
  }
  jfree(v);
}

/* ------------------------------------------------------------------ */
/* Op-tree fits (jacobian_init_tree, fit_tree.c)                        */
/* ------------------------------------------------------------------ */
int jacobian_init_tree(int n_handles, int *handles, int n_nodes, int *parent, int *node_model,
                       int *op_start, int *op_count, int n_ops, int *op_code, int *op_flags,
                       int *op_tau, int *op_iarg, int *op_darg, int n_iargs, int *iargs, int n_dargs, double *dargs,
                       double *root_x, double *root_p, int n_theta, double *theta0,
                       int *theta_idx, int *log_flags, int n_targets, int *target_kind,
                       int *target_index, double *target_scale, int *obs_off, int *obs_n,
                       int n_points, double *data_y, int solver_id, double rtol, double atol,
                       double target_residual_norm, int progress_interval);
int jacobian_chunk(int maxfev);
void jacobian_get_params(double *out);
int jacobian_get_jacobian(double *out);
int jacobian_get_predictions(double *out);
int jacobian_failed_experiment(void);
double jacobian_get_residual_norm(void);
void jacobian_free(void);

static int handle_of(const char *name, int n_dir, const int *dir) {
  OtModel M;
  conformance_model(name, n_dir, dir, &M);
  intptr_t fns[8], grads[8];
  for (int f = 0; f < M.n_fns; f++) {
    fns[f] = (intptr_t)M.fns[f].fn;
    grads[f] = (intptr_t)M.fns[f].grad;
  }
  return ot_model_add(M.n_y, M.n_pars, (intptr_t)M.rhs, (intptr_t)M.jac, M.n_dir_p, M.dir_par,
                      (intptr_t)M.aug_direct, (intptr_t)M.aug_general, M.n_link, M.link, M.n_fns,
                      fns, grads, 0, 0, 0);
}

static void tree_fit_check(const char *what, int ok) {
  printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) failures++;
}

/* Two structures fitted together with one shared θ (decay's k = conserved's kf = 0.7):
 *   node 0 (decay)      x = x0, integrate to 1, emit [1]          (observes x at 1)
 *     node 1            k stays, integrate 1 more, emit [1, 2]    (from node 0, offset 1)
 *     node 2            x = 2 x, integrate 1 more, emit [2]       (from node 0)
 *   node 3 (conserved)  A, B = A0, B0, integrate to 2, emit [1, 2] (observes A)
 * Each shared prefix runs once per evaluation. */
static void test_tree_fit(void) {
  const double k = 0.7, x0 = 2.0, kr = 0.5, a0 = 1.0, b0 = 0.5;
  const int dir0[1] = {0};
  int h[2] = {handle_of("decay", 1, dir0), handle_of("conserved", 1, dir0)};
  /* ops: SET post init, RESTART, INTEGRATE, EMIT | RESTART, INTEGRATE, EMIT | SET pre double_x, ... */
  int iargs[64], n_i = 0, op_code[32], op_iarg[32], op_darg[32], n_o = 0, n_d = 0;
  double dargs[64];
#define OP(code) (op_code[n_o] = (code), op_iarg[n_o] = n_i, op_darg[n_o] = n_d, n_o++)
#define SET(pre, post, nfx, fx0, nqx, qx0, qx1)                                       \
  do {                                                                                \
    OP(OT_SET);                                                                       \
    iargs[n_i++] = (pre), iargs[n_i++] = (post), iargs[n_i++] = 0, iargs[n_i++] = (nfx); \
    if (nfx) iargs[n_i++] = (fx0);                                                     \
    iargs[n_i++] = 0, iargs[n_i++] = 0, iargs[n_i++] = 0, iargs[n_i++] = (nqx);           \
    if (nqx > 0) iargs[n_i++] = (qx0);                                                 \
    if (nqx > 1) iargs[n_i++] = (qx1);                                                 \
  } while (0)
  int op_start[4], op_count[4];
  /* node 0 */
  op_start[0] = n_o;
  SET(-1, 0, 0, 0, 1, 0, 0);
  OP(OT_RESTART);
  OP(OT_INTEGRATE), iargs[n_i++] = 1, dargs[n_d++] = 1.0, dargs[n_d++] = 1.0;
  OP(OT_EMIT), dargs[n_d++] = NAN;
  op_count[0] = n_o - op_start[0];
  /* node 1 */
  op_start[1] = n_o;
  OP(OT_RESTART);
  OP(OT_INTEGRATE), iargs[n_i++] = 2, dargs[n_d++] = 1.0, dargs[n_d++] = 0.0, dargs[n_d++] = 1.0;
  OP(OT_EMIT), dargs[n_d++] = NAN;
  op_count[1] = n_o - op_start[1];
  /* node 2 */
  op_start[2] = n_o;
  SET(2, -1, 1, 0, 0, 0, 0);
  OP(OT_RESTART);
  OP(OT_INTEGRATE), iargs[n_i++] = 1, dargs[n_d++] = 1.0, dargs[n_d++] = 1.0;
  OP(OT_EMIT), dargs[n_d++] = NAN;
  op_count[2] = n_o - op_start[2];
  /* node 3 */
  op_start[3] = n_o;
  SET(-1, 0, 0, 0, 2, 0, 1);
  OP(OT_RESTART);
  OP(OT_INTEGRATE), iargs[n_i++] = 2, dargs[n_d++] = 2.0, dargs[n_d++] = 1.0, dargs[n_d++] = 2.0;
  OP(OT_EMIT), dargs[n_d++] = NAN;
  op_count[3] = n_o - op_start[3];
#undef OP
#undef SET
  int parent[4] = {-1, 0, 0, -1}, node_model[4] = {0, 0, 0, 1};
  /* roots: decay x = 4 (replaced by init), p = [k, x0, a]; conserved [A, B], [kf, kr, A0, B0] */
  double root_x[3] = {4.0, 0.0, 0.0}, root_p[7] = {0.3, x0, 0.0, 0.3, kr, a0, b0};
  /* θ = k (decay index 0) = kf (conserved index 0) */
  int theta_idx[2] = {0, 0}, log_flags[1] = {1};
  /* targets: x (decay state 0, conserved none), A (decay none, conserved state 0) */
  int target_kind[2] = {TARGET_STATE, TARGET_STATE}, target_index[4] = {0, -1, -1, 0};
  double target_scale[2] = {1.0, 1.0};
  int obs_off[4] = {0, 1, 3, 4}, obs_n[4] = {1, 2, 1, 2};
  /* data (target-major per node): x then A */
  const double x1 = x0 * exp(-k);
  const double tot = a0 + b0, as = tot * kr / (k + kr);
  double data[12];
  for (int i = 0; i < 12; i++) data[i] = NAN;
  data[2 * 0 + 0] = x1;                            /* node 0: x at 1 */
  data[2 * 1 + 0] = x1;                            /* node 1: x at offset 1 + 0 */
  data[2 * 1 + 1] = x1 * exp(-k);                  /* node 1: x at 1 + 1 */
  data[2 * 3 + 0] = 2 * x1 * exp(-k);              /* node 2: x at 1 + 1 */
  data[2 * 4 + 2 + 0] = as + (a0 - as) * exp(-(k + kr) * 1.0); /* node 3: A at 1 */
  data[2 * 4 + 2 + 1] = as + (a0 - as) * exp(-(k + kr) * 2.0); /* node 3: A at 2 */
  double theta0[1] = {0.3};
  int rc = jacobian_init_tree(2, h, 4, parent, node_model, op_start, op_count, n_o, op_code, NULL, NULL,
                              op_iarg, op_darg, n_i, iargs, n_d, dargs, root_x, root_p, 1, theta0,
                              theta_idx, log_flags, 2, target_kind, target_index, target_scale,
                              obs_off, obs_n, 6, data, SOLVER_RADAU5, 1e-10, 1e-12, -1.0, 0);
  tree_fit_check("tree fit: init", rc == 0);
  if (rc == 0) {
    /* the Jacobian against central differences of the residuals at the start */
    double J[12], pred_hi[12], pred_lo[12];
    jacobian_get_jacobian(J);
    const double hstep = 1e-6;
    double th = log(0.3) + hstep, tl = log(0.3) - hstep;
    double pr[7];
    memcpy(pr, root_p, sizeof pr);
    double worst = 0.0;
    /* residual(θ) via fresh sessions at θ ± h (no chunk run) */
    for (int side = 0; side < 2; side++) {
      double t0[1] = {exp(side ? tl : th)};
      jacobian_free();
      jacobian_init_tree(2, h, 4, parent, node_model, op_start, op_count, n_o, op_code, NULL, NULL, op_iarg,
                         op_darg, n_i, iargs, n_d, dargs, root_x, root_p, 1, t0, theta_idx,
                         log_flags, 2, target_kind, target_index, target_scale, obs_off, obs_n,
                         6, data, SOLVER_RADAU5, 1e-10, 1e-12, -1.0, 0);
      jacobian_get_predictions(side ? pred_lo : pred_hi);
    }
    for (int i = 0; i < 12; i++) {
      if (isnan(data[i])) continue;
      const double fd = (pred_hi[i] - pred_lo[i]) / (2 * hstep);
      const double err = fabs(J[i] - fd) / fmax(fabs(fd), 1e-3);
      if (!(err <= worst)) worst = err;
    }
    printf("     (worst relative Jacobian error vs central differences %.2e)\n", worst);
    tree_fit_check("tree fit: Jacobian = central differences (1e-5)", worst < 1e-5);
    jacobian_free();
    rc = jacobian_init_tree(2, h, 4, parent, node_model, op_start, op_count, n_o, op_code, NULL, NULL,
                            op_iarg, op_darg, n_i, iargs, n_d, dargs, root_x, root_p, 1, theta0,
                            theta_idx, log_flags, 2, target_kind, target_index, target_scale,
                            obs_off, obs_n, 6, data, SOLVER_RADAU5, 1e-10, 1e-12, -1.0, 0);
    int info = 5;
    for (int c = 0; c < 100 && info == 5; c++) info = jacobian_chunk(20);
    double out[1];
    jacobian_get_params(out);
    printf("     (k = %.12f, info %d)\n", out[0], info);
    tree_fit_check("tree fit: two structures, shared `from` prefix: k = 0.7",
                   info >= 1 && info <= 4 && fabs(out[0] - k) / k < 1e-6);
    jacobian_free();
  }
  ot_model_remove(h[0]);
  ot_model_remove(h[1]);

  /* A condition that fails at the start (a steady state of growth): -9, naming its node */
  int hg = handle_of("growth", 1, dir0);
  int g_code[3] = {OT_RESTART, OT_STEADY, OT_EMIT}, g_iarg[3] = {0, 0, 5}, g_darg[3] = {0, 0, 2};
  int g_iargs[5] = {OT_SS_WINDOWS, 0, OT_SS_SENS_IFT, 1, 0};
  double g_dargs[3] = {1e-6, 100.0, NAN};
  int g_start[1] = {0}, g_count[1] = {3}, g_parent[1] = {-1}, g_model[1] = {0};
  double gx[1] = {0.0}, gp[1] = {1.0}, gdata[1] = {1.0}, gth[1] = {1.0}, gsc[1] = {1.0};
  int gti[1] = {0}, glog[1] = {0}, gkind[1] = {TARGET_STATE}, gtidx[1] = {0}, goff[1] = {0},
      gn[1] = {1};
  rc = jacobian_init_tree(1, &hg, 1, g_parent, g_model, g_start, g_count, 3, g_code, NULL, NULL, g_iarg,
                          g_darg, 5, g_iargs, 3, g_dargs, gx, gp, 1, gth, gti, glog, 1, gkind,
                          gtidx, gsc, goff, gn, 1, gdata, SOLVER_RADAU5, 1e-8, 1e-10, -1.0, 0);
  tree_fit_check("tree fit: a failing start condition -> -9, its node",
                 rc == -9 && jacobian_failed_experiment() == 0);
  ot_model_remove(hg);
}

/* A fit across an edit inside one stage chain (SWITCH), θ = k (log), data made at k = 0.7:
 *   decay   x = x0, integrate to 1, emit [1]                    (row 0: x)
 *   switch  -> isomer (y = 0 and r = 0.25 added, x / k / x0 kept, a dropped)
 *   isomer  integrate 1 more, emit [0.5, 1]                     (rows 1, 2: x, y)
 * Each row is read in its op's model: y doesn't exist in row 0's. */
static void test_tree_fit_switch(void) {
  const double k = 0.7, x0 = 2.0, r = 0.25;
  const int dir_decay[1] = {0}, dir_iso[1] = {1}; /* k in each */
  int h[2] = {handle_of("decay", 1, dir_decay), handle_of("isomer", 1, dir_iso)};
  int op_code[8] = {OT_SET,    OT_RESTART, OT_INTEGRATE, OT_EMIT,
                    OT_SWITCH, OT_RESTART, OT_INTEGRATE, OT_EMIT};
  /* SET [pre, post = init, n_fp, n_fx, n_cp, n_cx, n_qp, n_qx = 1, x]; INTEGRATE [1];
   * SWITCH [isomer, src_x (y added, x), src_p (r added, k, x0)]; INTEGRATE [2] */
  int iargs[17] = {-1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, -1, 0, -1, 0, 1, 2};
  int op_iarg[8] = {0, 9, 9, 10, 10, 16, 16, 17};
  /* INTEGRATE to 1 at [1]; EMIT; SWITCH defaults y, r and their dp/dθ rows; INTEGRATE to 1
   * at [0.5, 1]; EMIT */
  double dargs[11] = {1.0, 1.0, NAN, 0.0, r, 0.0, 0.0, 1.0, 0.5, 1.0, NAN};
  int op_darg[8] = {0, 0, 0, 2, 3, 7, 7, 10};
  int parent[1] = {-1}, node_model[1] = {0}, op_start[1] = {0}, op_count[1] = {8};
  double root_x[1] = {4.0}, root_p[3] = {0.3, x0, 0.0}, theta0[1] = {0.3};
  int theta_idx[2] = {0, 1}, log_flags[1] = {1};
  /* targets x, y, z: x in both models, y in isomer only, z in neither */
  int kind[3] = {TARGET_STATE, TARGET_STATE, TARGET_STATE};
  int index2[4] = {0, -1, 1, 0}, index3[6] = {0, -1, -1, 1, 0, -1}; /* [model][target] */
  double scale[3] = {1.0, 1.0, 1.0};
  int obs_off[1] = {0}, obs_n[1] = {3};
  /* data, target-major: x at 1, 1.5, 2; y at 1.5, 2 */
  const double x1 = x0 * exp(-k), yss = x1 * k / (k + r);
  double data[9];
  for (int i = 0; i < 9; i++) data[i] = NAN;
  data[0] = x1;
  for (int j = 1; j < 3; j++) {
    const double y = yss * (1 - exp(-(k + r) * 0.5 * j));
    data[j] = x1 - y;
    data[3 + j] = y;
  }
#define INIT(n_t, th, d)                                                                    \
  jacobian_init_tree(2, h, 1, parent, node_model, op_start, op_count, 8, op_code, NULL, NULL, \
                     op_iarg, op_darg, 17, iargs, 11, dargs, root_x, root_p, 1, th,           \
                     theta_idx, log_flags, n_t, kind, n_t == 2 ? index2 : index3, scale,      \
                     obs_off, obs_n, 3, d, SOLVER_RADAU5, 1e-10, 1e-12, -1.0, 0)
  int rc = INIT(2, theta0, data);
  tree_fit_check("tree fit switch: init", rc == 0);
  if (rc == 0) {
    double J[6], pred[6], hi[6], lo[6];
    jacobian_get_jacobian(J);
    jacobian_get_predictions(pred);
    tree_fit_check("tree fit switch: y has no value in decay's row",
                   isnan(pred[3]) && J[3] == 0.0 && isfinite(pred[4]) && isfinite(pred[5]));
    const double hstep = 1e-6;
    for (int side = 0; side < 2; side++) {
      double t0[1] = {exp(log(0.3) + (side ? -hstep : hstep))};
      jacobian_free();
      INIT(2, t0, data);
      jacobian_get_predictions(side ? lo : hi);
    }
    double worst = 0.0;
    for (int i = 0; i < 6; i++) {
      if (isnan(data[i])) continue;
      const double fd = (hi[i] - lo[i]) / (2 * hstep);
      const double err = fabs(J[i] - fd) / fmax(fabs(fd), 1e-3);
      if (!(err <= worst)) worst = err;
    }
    printf("     (worst relative Jacobian error vs central differences %.2e)\n", worst);
    tree_fit_check("tree fit switch: Jacobian = central differences (1e-5)", worst < 1e-5);
    jacobian_free();
    INIT(2, theta0, data);
    int info = 5;
    for (int c = 0; c < 100 && info == 5; c++) info = jacobian_chunk(20);
    double out[1];
    jacobian_get_params(out);
    printf("     (k = %.12f, info %d)\n", out[0], info);
    tree_fit_check("tree fit switch: k = 0.7 across decay and isomer",
                   info >= 1 && info <= 4 && fabs(out[0] - k) / k < 1e-6);
    jacobian_free();
  }
  /* data for y in decay's row: skipped there (MxlPy drops a stage's missing prediction) */
  double data_y0[9];
  memcpy(data_y0, data, sizeof data);
  data_y0[3] = 1.0;
  rc = INIT(2, theta0, data_y0);
  {
    double J[6] = {0}, pred[6] = {0}, J0[6] = {0};
    int failed = 0;
    if (rc == 0) {
      jacobian_get_jacobian(J);
      jacobian_get_predictions(pred);
      failed = jacobian_failed_experiment() >= 0;
    }
    jacobian_free();
    if (INIT(2, theta0, data) == 0) jacobian_get_jacobian(J0);
    jacobian_free();
    int same = 1;
    for (int i = 0; i < 6; i++) same &= J[i] == J0[i];
    tree_fit_check("tree fit switch: data of a target the stage lacks is skipped",
                   rc == 0 && isnan(pred[3]) && same && !failed);
  }
  /* a target no stage of the node has, with data: -3; without: fine */
  double data_z[9];
  memcpy(data_z, data, 6 * sizeof(double));
  data_z[6] = data_z[7] = data_z[8] = NAN;
  rc = INIT(3, theta0, data_z);
  tree_fit_check("tree fit switch: a target in no stage, no data -> 0", rc == 0);
  jacobian_free();
  data_z[8] = 1.0;
  rc = INIT(3, theta0, data_z);
  tree_fit_check("tree fit switch: a target in no stage, with data -> -3", rc == -3);
  jacobian_free();
#undef INIT
  ot_model_remove(h[0]);
  ot_model_remove(h[1]);
}

/* ------------------------------------------------------------------ */
/* Fit vectors (tests/conformance/fit): jacobian_init_tree             */
/* ------------------------------------------------------------------ */
/* The index of name in a NULL-terminated name lookup of model, -1 if it has none. */
static int soft_idx(const char *(*lookup)(const char *, int), const char *model, const char *name) {
  for (int i = 0;; i++) {
    const char *s = lookup(model, i);
    if (!s) return -1;
    if (strcmp(s, name) == 0) return i;
  }
}

/* One fit vector with every solver it lists: predictions and the Jacobian at θ0, then the
 * fitted θ (the format: MxlPy scripts/op_tree_vectors.py, "Op-tree fits"). */
static void run_fit_vector(const char *path) {
  JVal *v = jparse_file(path);
  if (!v) {
    printf("FAIL %s: unreadable\n", path);
    failures++;
    return;
  }
  const char *name = jstr(jget(v, "name"));
  static Models ms;
  if (build_models(v, &ms) != 0) {
    printf("FAIL %s: unknown model\n", name);
    failures++;
    jfree(v);
    return;
  }
  const JVal *models = jget(v, "models"), *nodes = jget(v, "nodes");
  static Wire w;
  build_nodes(nodes, &ms, 0, &w);
  int handles[MAX_MODELS];
  for (int m = 0; m < ms.n; m++) {
    const OtModel *M = &ms.M[m];
    intptr_t fns[8], grads[8];
    for (int f = 0; f < M->n_fns; f++) {
      fns[f] = (intptr_t)M->fns[f].fn;
      grads[f] = (intptr_t)M->fns[f].grad;
    }
    handles[m] = ot_model_add(M->n_y, M->n_pars, (intptr_t)M->rhs, (intptr_t)M->jac, M->n_dir_p,
                              M->dir_par, (intptr_t)M->aug_direct, (intptr_t)M->aug_general,
                              M->n_link, M->link, M->n_fns, fns, grads, M->n_derived,
                              (intptr_t)M->derived, (intptr_t)M->derived_grad);
  }
  /* roots, concatenated in root order in their start models */
  const JVal *roots = jget(v, "roots");
  static double rx[256], rp[256];
  int nx = 0, np = 0;
  for (int i = 0, k = 0; i < roots->n; i++, k++) {
    while (w.parent[k] >= 0) k++;
    const Names *nm = &ms.nm[w.model[k]];
    const JVal *x = jget(roots->vals[i], "x"), *p = jget(roots->vals[i], "p");
    for (int q = 0; q < x->n; q++) rx[nx + var_idx(nm, x->keys[q])] = x->vals[q]->num;
    for (int q = 0; q < p->n; q++) rp[np + par_idx(nm, p->keys[q])] = p->vals[q]->num;
    nx += nm->n_y;
    np += nm->n_pars;
  }
  /* θ: per model the parameter each θ feeds (-1: none) */
  const JVal *theta = jget(v, "theta"), *theta0 = jget(v, "theta0"), *logv = jget(v, "log");
  const int n_theta = theta->n;
  int theta_idx[MAX_MODELS * 16], log_flags[16];
  double th0[16];
  for (int r = 0; r < n_theta; r++) {
    th0[r] = theta0->vals[r]->num;
    log_flags[r] = (int)logv->vals[r]->num;
  }
  for (int m = 0; m < ms.n; m++) {
    const JVal *map = jget(models->vals[m], "theta");
    for (int r = 0; r < n_theta; r++) {
      const char *s = jstr(map->vals[r]);
      theta_idx[m * n_theta + r] = s ? par_idx(&ms.nm[m], s) : -1;
    }
  }
  /* targets: per model its state or derived index, -1 if it has none */
  const JVal *targets = jget(v, "targets"), *scale = jget(v, "scale");
  const int n_t = targets->n;
  int kind[16], tindex[MAX_MODELS * 16];
  double tscale[16];
  for (int t = 0; t < n_t; t++) {
    const char *tn = jstr(jget(targets->vals[t], "name"));
    kind[t] = strcmp(jstr(jget(targets->vals[t], "kind")), "state") == 0 ? TARGET_STATE
                                                                          : TARGET_DERIVED;
    tscale[t] = scale->vals[t]->num;
    for (int m = 0; m < ms.n; m++)
      tindex[m * n_t + t] = soft_idx(kind[t] == TARGET_STATE ? conformance_variable
                                                             : conformance_derived,
                                     ms.nm[m].model, tn);
  }
  int obs_off[64], obs_n[64], n_points = 0;
  for (int k = 0; k < w.n_nodes; k++) {
    obs_n[k] = (int)jnum(jget(nodes->vals[k], "obs_n"), 0);
    obs_off[k] = n_points;
    n_points += obs_n[k];
  }
  const JVal *data = jget(v, "data"), *exp = jget(v, "expected");
  const int m_rows = n_t * n_points;
  static double y[MAX_N], pred[MAX_N], J[MAX_N];
  for (int i = 0; i < m_rows; i++) y[i] = jnum(data->vals[i], NAN);
  const double rtol = jnum(jget(v, "rtol"), 1e-6), atol = jnum(jget(v, "atol"), 1e-9);
  const double fit_rtol = jnum(jget(v, "fit_rtol"), 1e-4);
  const JVal *want_model = jget(exp, "model"), *want_res = jget(exp, "residuals");
  const JVal *want_jac = jget(exp, "jacobian"), *want_theta = jget(exp, "theta");
  const JVal *solvers = jget(v, "solvers");
  for (int si = 0; si < solvers->n; si++) {
    const int solver = (int)solvers->vals[si]->num;
    const int before = failures;
    const int rc = jacobian_init_tree(
        ms.n, handles, w.n_nodes, w.parent, w.model, w.op_start, w.op_count, w.n_ops, w.op_code,
        NULL, NULL, w.op_iarg, w.op_darg, w.n_iargs, w.iargs, w.n_dargs, w.dargs, rx, rp, n_theta,
        th0, theta_idx, log_flags, n_t, kind, tindex, tscale, obs_off, obs_n, n_points, y, solver,
        jnum(jget(v, "solver_rtol"), 1e-10), jnum(jget(v, "solver_atol"), 1e-12), -1.0, 0);
    if (rc != 0) {
      printf("FAIL %s [solver %d]: jacobian_init_tree returned %d\n", name, solver, rc);
      failures++;
      continue;
    }
    jacobian_get_predictions(pred);
    jacobian_get_jacobian(J);
    for (int i = 0; i < m_rows; i++) {
      const JVal *wm = want_model->vals[i];
      if (wm->type != J_NULL) check("model", name, solver, pred[i], wm->num, rtol, atol);
      for (int r = 0; r < n_theta; r++)
        check("jacobian", name, solver, J[r * m_rows + i], want_jac->vals[i]->vals[r]->num, rtol,
              atol);
    }
    /* residuals in the flat layout: target t of node k's block */
    for (int k = 0; k < w.n_nodes; k++)
      for (int t = 0; t < n_t; t++)
        for (int j = 0; j < obs_n[k]; j++) {
          const int i = n_t * obs_off[k] + t * obs_n[k] + j;
          const double res = isnan(y[i]) ? 0.0 : (pred[i] - y[i]) / tscale[t];
          check("residual", name, solver, res, want_res->vals[i]->num, rtol, atol);
        }
    int info = 5;
    for (int c = 0; c < 200 && info == 5; c++) info = jacobian_chunk(20);
    double got[16];
    jacobian_get_params(got);
    if (!(info >= 1 && info <= 4)) {
      printf("FAIL %s [solver %d]: fit ended with info %d\n", name, solver, info);
      failures++;
    }
    for (int r = 0; r < n_theta; r++)
      check("theta", name, solver, got[r], want_theta->vals[r]->num, fit_rtol, 0.0);
    jacobian_free();
    if (failures == before) printf("ok   %s [solver %d]\n", name, solver);
  }
  for (int m = 0; m < ms.n; m++) ot_model_remove(handles[m]);
  jfree(v);
}

static int cmp(const void *a, const void *b) { return strcmp(*(char *const *)a, *(char *const *)b); }

/* Host experiments (jacobian_tree_host): one op-tree node (decay: x = x0, integrate to 1,
 * observe x) and one host condition whose residual is 3 (θ - 0.7) with Jacobian 3. The fit
 * finds k = 0.7; the host rows sit after the data rows with the log chain applied; a host
 * condition failing at the start is experiment n_nodes + h. */
int jacobian_tree_host(int n_host, int *host_m, intptr_t fn);
static int g_host_calls, g_host_fail;
static int host_fn(int exp, int n_theta, const double *theta, int want_jac, double *res,
                   double *jac) {
  g_host_calls++;
  if (exp != 0 || n_theta != 1 || g_host_fail) return 1;
  res[0] = 3.0 * (theta[0] - 0.7);
  if (want_jac) jac[0] = 3.0;
  return 0;
}

static void test_tree_fit_host(void) {
  const double k = 0.7, x0 = 2.0;
  const int dir0[1] = {0};
  int h = handle_of("decay", 1, dir0);
  int code[4] = {OT_SET, OT_RESTART, OT_INTEGRATE, OT_EMIT};
  /* SET [pre, post = init, n_fp, n_fx, n_cp, n_cx, n_qp, n_qx = 1, x], INTEGRATE [1 point] */
  int iargs[10] = {-1, 0, 0, 0, 0, 0, 0, 1, 0, 1};
  int iarg[4] = {0, 9, 9, 9}, darg[4] = {0, 0, 0, 2};
  double dargs[3] = {1.0, 1.0, NAN};
  int start[1] = {0}, count[1] = {4}, parent[1] = {-1}, model[1] = {0};
  double rx[1] = {4.0}, rp[3] = {0.3, x0, 0.0}, th0[1] = {0.3}, sc[1] = {1.0};
  double data[1] = {x0 * exp(-k)};
  int ti[1] = {0}, lg[1] = {1}, kind[1] = {TARGET_STATE}, tidx[1] = {0}, off[1] = {0}, n[1] = {1};
  int host_m[1] = {1};
#define INIT()                                                                                 \
  jacobian_init_tree(1, &h, 1, parent, model, start, count, 4, code, NULL, NULL, iarg, darg, 10, \
                     iargs, 3, dargs, rx, rp, 1, th0, ti, lg, 1, kind, tidx, sc, off, n, 1, data, \
                     SOLVER_RADAU5, 1e-10, 1e-12, -1.0, 0)
  g_host_fail = 0;
  tree_fit_check("tree fit host: pending", jacobian_tree_host(1, host_m, (intptr_t)host_fn) == 0);
  int rc = INIT();
  tree_fit_check("tree fit host: init", rc == 0);
  if (rc == 0) {
    double J[2], pred[2];
    jacobian_get_jacobian(J);
    jacobian_get_predictions(pred);
    tree_fit_check("tree fit host: Jacobian row 3 θ (log chain)", fabs(J[1] - 3.0 * 0.3) < 1e-12);
    tree_fit_check("tree fit host: no model value", isnan(pred[1]) && isfinite(pred[0]));
    int info = 5;
    for (int c = 0; c < 100 && info == 5; c++) info = jacobian_chunk(20);
    double out[1];
    jacobian_get_params(out);
    tree_fit_check("tree fit host: k = 0.7",
                   info >= 1 && info <= 4 && fabs(out[0] - k) / k < 1e-6 && g_host_calls > 2);
    jacobian_free();
  }
  /* consumed: the next session has no host rows */
  rc = INIT();
  {
    double J[2] = {NAN, -1.0};
    jacobian_get_jacobian(J);
    tree_fit_check("tree fit host: consumed by init", rc == 0 && J[1] == -1.0);
  }
  jacobian_free();
  g_host_fail = 1;
  jacobian_tree_host(1, host_m, (intptr_t)host_fn);
  rc = INIT();
  tree_fit_check("tree fit host: a failing host condition at the start is experiment n_nodes + h",
                 rc == -9 && jacobian_failed_experiment() == 1);
  jacobian_free();
#undef INIT
  tree_fit_check("tree fit host: invalid", jacobian_tree_host(1, host_m, 0) == -3);
  ot_model_remove(h);
}

/* Re-entrant host experiments (op-tree.md "Fits"): the host condition runs the executor
 * itself (ot_run_tree with forward sensitivities: decay from x0 = 2, observed at t = 0.5 and
 * 1.5) inside the tree fit's callback. The fit's iterates must be bit-identical to the same fit
 * fed the recorded host results without any nested run: a nested run that clobbered fit state
 * (a file-static of the forward path, the session, the tree problem) would change them.
 * A host condition failing mid-fit is a rejected step, not the end of the fit. */
#define REENT_MAX 4096
static int g_reent_mode; /* 0 nested executor run, 1 replay, 2 nested + fail once */
static int g_reent_n, g_reent_handle, g_reent_fail_at, g_reent_bad;
static double g_reent_theta[REENT_MAX], g_reent_res[REENT_MAX][2], g_reent_jac[REENT_MAX][2];
static int g_reent_want[REENT_MAX], g_reent_rc[REENT_MAX];

/* The nested run: x(t) and dx/dk at t = 0.5, 1.5 for decay at k (natural θ). */
static int reent_nested(double k, double *res, double *jac) {
  int code[4] = {OT_SET, OT_RESTART, OT_INTEGRATE, OT_EMIT};
  int iargs[11] = {-1, 0, 0, 0, 0, 0, 0, 1, 0, 2};
  int iarg[4] = {0, 9, 9, 9}, darg[4] = {0, 0, 0, 3};
  double dargs[4] = {2.0, 0.5, 1.5, NAN};
  int start[1] = {0}, count[1] = {4}, parent[1] = {-1}, model[1] = {0}, flags[1] = {OT_NODE_RECORD};
  double rx[1] = {4.0}, rp[3] = {k, 2.0, 0.0}, rS[1] = {0.0}, rP[3] = {1.0, 0.0, 0.0};
  double off[1] = {0.0};
  int rc = ot_run_tree(1, &g_reent_handle, 1, parent, model, flags, start, count, 4, code, NULL,
                       NULL, iarg, darg, 10, iargs, 4, dargs, rx, rp, rS, rP, off,
                       SOLVER_RADAU5, 1e-10, 1e-12, 0, 1);
  if (rc != 0 || ot_result_rows() != 2) return 1;
  double x[2], S[2];
  ot_result_get_rows(NULL, NULL, NULL, NULL, x, NULL, S, NULL);
  const double k_true = 0.7;
  res[0] = x[0] - 2.0 * exp(-k_true * 0.5);
  res[1] = x[1] - 2.0 * exp(-k_true * 1.5);
  if (jac) {
    jac[0] = S[0];
    jac[1] = S[1];
  }
  return 0;
}

static int reent_host(int exp, int n_theta, const double *theta, int want_jac, double *res,
                      double *jac) {
  if (exp != 0 || n_theta != 1 || g_reent_n >= REENT_MAX) return 1;
  const int i = g_reent_n++;
  if (g_reent_mode == 1) {
    /* replay: same call sequence, same θ bit for bit */
    if (memcmp(&g_reent_theta[i], &theta[0], sizeof(double)) != 0 || g_reent_want[i] != want_jac)
      g_reent_bad++;
    res[0] = g_reent_res[i][0];
    res[1] = g_reent_res[i][1];
    if (want_jac) {
      jac[0] = g_reent_jac[i][0];
      jac[1] = g_reent_jac[i][1];
    }
    return g_reent_rc[i];
  }
  int rc = (g_reent_mode == 2 && i == g_reent_fail_at) ? 1 : reent_nested(theta[0], res, want_jac ? jac : NULL);
  g_reent_theta[i] = theta[0];
  g_reent_want[i] = want_jac;
  g_reent_rc[i] = rc;
  g_reent_res[i][0] = res[0];
  g_reent_res[i][1] = res[1];
  g_reent_jac[i][0] = want_jac ? jac[0] : 0.0;
  g_reent_jac[i][1] = want_jac ? jac[1] : 0.0;
  return rc;
}

static void test_tree_fit_host_reentrant(void) {
  const double x0 = 2.0;
  const int dir0[1] = {0};
  int h = handle_of("decay", 1, dir0);
  g_reent_handle = handle_of("decay", 1, dir0);
  /* the tree node: decay at k observed at t = 1 (data from k = 0.7) */
  int code[4] = {OT_SET, OT_RESTART, OT_INTEGRATE, OT_EMIT};
  int iargs[10] = {-1, 0, 0, 0, 0, 0, 0, 1, 0, 1};
  int iarg[4] = {0, 9, 9, 9}, darg[4] = {0, 0, 0, 2};
  double dargs[3] = {1.0, 1.0, NAN};
  int start[1] = {0}, count[1] = {4}, parent[1] = {-1}, model[1] = {0};
  double rx[1] = {4.0}, rp[3] = {0.3, x0, 0.0}, th0[1] = {0.3}, sc[1] = {1.0};
  double data[1] = {x0 * exp(-0.7)};
  int ti[1] = {0}, lg[1] = {1}, kind[1] = {TARGET_STATE}, tidx[1] = {0}, off[1] = {0}, n[1] = {1};
  int host_m[1] = {2};
  double out[3][1];
  int info[3], calls[3];
  for (int mode = 0; mode < 3; mode++) {
    g_reent_mode = mode;
    g_reent_n = 0;
    g_reent_bad = 0;
    g_reent_fail_at = 3; /* a trial point of the first chunk, past the start evaluation */
    jacobian_tree_host(1, host_m, (intptr_t)reent_host);
    int rc = jacobian_init_tree(1, &h, 1, parent, model, start, count, 4, code, NULL, NULL, iarg,
                                darg, 10, iargs, 3, dargs, rx, rp, 1, th0, ti, lg, 1, kind, tidx,
                                sc, off, n, 1, data, SOLVER_RADAU5, 1e-10, 1e-12, -1.0, 0);
    info[mode] = -100 + rc;
    if (rc == 0) {
      info[mode] = 5;
      for (int c = 0; c < 100 && info[mode] == 5; c++) info[mode] = jacobian_chunk(20);
      jacobian_get_params(out[mode]);
    }
    calls[mode] = g_reent_n;
    jacobian_free();
  }
  tree_fit_check("tree fit host re-entrant: converges to k = 0.7",
                 info[0] >= 1 && info[0] <= 4 && fabs(out[0][0] - 0.7) / 0.7 < 1e-6);
  tree_fit_check("tree fit host re-entrant: bit-identical to the replayed fit",
                 info[1] == info[0] && calls[1] == calls[0] && g_reent_bad == 0 &&
                     memcmp(out[0], out[1], sizeof(double)) == 0);
  /* mode 2 ran last: g_reent_* hold its record */
  int rejected = g_reent_n > g_reent_fail_at && g_reent_rc[g_reent_fail_at] != 0;
  tree_fit_check("tree fit host re-entrant: a failing call mid-fit is a rejected step",
                 rejected && info[2] >= 1 && info[2] <= 4 && fabs(out[2][0] - 0.7) / 0.7 < 1e-6);
  ot_model_remove(g_reent_handle);
  ot_model_remove(h);
}
#undef REENT_MAX

/* Two nodes sharing one op range (here in different models) are rejected: rows are sized by
 * their op's model, which a shared op can't have for both. */
static void test_shared_op_range(void) {
  OtModel M[2];
  conformance_model("decay", 0, NULL, &M[0]);
  conformance_model("isomer", 0, NULL, &M[1]);
  int parent[2] = {-1, -1}, model[2] = {0, 1}, flags[2] = {1, 1};
  int start[2] = {0, 0}, count[2] = {1, 1}, code[1] = {OT_RESTART}, ia[1] = {0}, da[1] = {0};
  OtTree T = {2, parent, model, flags, start, count, 1, code, NULL, NULL, ia, da, 0, NULL, 0, NULL};
  OtOptions opt = {0, 1e-8, 1e-8, 0, 0, 0.0};
  const int rc = ot_check(M, 2, &T, &opt);
  if (rc != OT_BAD_TREE) {
    printf("FAIL shared op range: ot_check returned %d, expected OT_BAD_TREE\n", rc);
    failures++;
  } else {
    printf("ok   shared op range rejected\n");
  }
}

/* Runs every fit vector in dir (sorted); their count. */
static int run_fit_dir(const char *dir) {
  DIR *d = opendir(dir);
  if (!d) return 0;
  char *files[64];
  int n = 0;
  struct dirent *e;
  while ((e = readdir(d)) && n < 64) {
    const size_t len = strlen(e->d_name);
    if (len > 5 && strcmp(e->d_name + len - 5, ".json") == 0) {
      files[n] = (char *)malloc(strlen(dir) + len + 2);
      sprintf(files[n++], "%s/%s", dir, e->d_name);
    }
  }
  closedir(d);
  qsort(files, (size_t)n, sizeof files[0], cmp);
  for (int i = 0; i < n; i++) {
    run_fit_vector(files[i]);
    free(files[i]);
  }
  return n;
}

/* ------------------------------------------------------------------ */
/* Adjoint vectors (tests/conformance/adjoint): ot_run_taped + ot_backward */
/* ------------------------------------------------------------------ */

static int g_recomputed = 0; /* vectors whose backward re-recorded its tapes (all solvers) */

/* The cotangent slot of name in model nm's row: a variable, else n_y + its derived index. */
static int cot_slot(const Names *nm, const char *name) {
  for (int i = 0; i < nm->n_y; i++)
    if (strcmp(conformance_variable(nm->model, i), name) == 0) return i;
  return nm->n_y + index_of(conformance_derived, nm->model, name);
}

static int n_derived_of(const Names *nm) {
  int n = 0;
  while (conformance_derived(nm->model, n)) n++;
  return n;
}

static void run_adjoint_vector(const char *path) {
  JVal *v = jparse_file(path);
  if (!v) {
    printf("FAIL %s: unreadable\n", path);
    failures++;
    return;
  }
  const char *name = jstr(jget(v, "name"));
  static Models ms;
  if (build_models(v, &ms) != 0) {
    printf("FAIL %s: unknown model\n", name);
    failures++;
    jfree(v);
    return;
  }
  const int base = model_idx(&ms, jstr(jget(v, "model")));
  const JVal *wrt = jget(v, "wrt");
  const int n_wrt = wrt->n;
  g_wrt = wrt;
  static Wire w;
  build_nodes(jget(v, "nodes"), &ms, base, &w);
  for (int o = 0; o < w.n_ops; o++)
    w.op_flags[o] = (w.op_code[o] == OT_INTEGRATE || w.op_code[o] == OT_STEADY) ? OT_FLAG_TAPE : 0;
  OtTree T = {w.n_nodes, w.parent, w.model, w.flags, w.op_start, w.op_count, w.n_ops,
              w.op_code, w.op_flags, w.op_tau, w.op_iarg, w.op_darg, w.n_iargs, w.iargs,
              w.n_dargs, w.dargs};
  OtTree F = T; /* the forward-sensitivity run of the same tree */
  F.op_flags = NULL; /* op_tau stays: the forward run applies the same shifts */

  const JVal *roots = jget(v, "roots");
  static double rx[16][8], rp[16][16], rS[16][64], rP[16][128];
  static int root_model[16];
  static size_t root_off[17];
  OtState states[16];
  root_off[0] = 0;
  for (int i = 0, k = 0; i < roots->n; i++, k++) {
    while (w.parent[k] >= 0) k++;
    root_model[i] = w.model[k];
    const Names *nm = &ms.nm[root_model[i]];
    const JVal *r = roots->vals[i], *x = jget(r, "x"), *p = jget(r, "p");
    for (int q = 0; q < x->n; q++) rx[i][var_idx(nm, x->keys[q])] = x->vals[q]->num;
    for (int q = 0; q < p->n; q++) rp[i][par_idx(nm, p->keys[q])] = p->vals[q]->num;
    memset(rS[i], 0, sizeof rS[i]);
    memset(rP[i], 0, sizeof rP[i]);
    for (int q = 0; q < n_wrt; q++) {
      const int j = par_or_none(nm, wrt->vals[q]->str);
      if (j >= 0) rP[i][q * nm->n_pars + j] = 1.0;
    }
    states[i] = (OtState){rx[i], rp[i], rS[i], rP[i], 0.0, 0.0};
    root_off[i + 1] = root_off[i] + (size_t)nm->n_y;
  }
  OtStart start = {roots->n, states};
  const JVal *exp = jget(v, "expected"), *solvers = jget(v, "solvers");
  const JVal *cots = jget(v, "cotangents"), *rows = jget(exp, "rows");
  const JVal *bw = jget(exp, "backward");
  const char *want_bw = bw ? jstr(jget(bw, "rc")) : NULL;
  const double rtol = jnum(jget(v, "rtol"), 1e-6), atol = jnum(jget(v, "atol"), 1e-9);
  int any_derived = 0, recomputed = 0;
  for (int si = 0; si < solvers->n; si++) {
    const int solver = (int)solvers->vals[si]->num;
    OtOptions opt = {solver, jnum(jget(v, "solver_rtol"), 1e-10),
                     jnum(jget(v, "solver_atol"), 1e-12), 0, n_wrt, 0.0};
    static Got g;
    memset(&g, 0, sizeof g);
    g.ms = &ms, g.op_model = w.op_model, g.end_model = w.end_model, g.n_wrt = 0;
    OtSink sink = {&g, on_row, on_node, NULL};
    const int before = failures;
    OtTape *tape = NULL;
    int rc = ot_run_taped(ms.M, ms.n, &T, &start, &opt, &sink, &tape);
    if (rc != 0) {
      printf("FAIL %s [solver %d]: ot_run_taped returned %d\n", name, solver, rc);
      failures++;
      continue;
    }
    /* the forward: statuses and rows (values) */
    const JVal *status = jget(exp, "status");
    for (int k = 0; k < status->n; k++) {
      const char *s = status->vals[k]->str;
      const int ok = strcmp(s, "ok") == 0 ? g.status[k] == OT_OK
                     : strcmp(s, "skipped") == 0 ? g.status[k] == OT_SKIPPED
                                                 : g.status[k] < 0;
      if (!ok) {
        printf("FAIL %s [solver %d]: node %d status %d, expected %s\n", name, solver, k,
               g.status[k], s);
        failures++;
      }
    }
    if (rows->n != g.n_rows || ot_tape_rows(tape) != g.n_rows) {
      printf("FAIL %s [solver %d]: %d rows (tape %d), expected %d\n", name, solver, g.n_rows,
             ot_tape_rows(tape), rows->n);
      failures++;
      ot_tape_free(tape);
      continue;
    }
    /* row cotangents, each in its row's op's model */
    static double cot[4096];
    size_t off = 0;
    for (int r = 0; r < rows->n; r++) {
      const Names *nm = &ms.nm[w.op_model[g.row_op[r]]];
      const JVal *x = jget(rows->vals[r], "x");
      char what[128];
      for (int k = 0; k < x->n; k++) {
        snprintf(what, sizeof what, "row %d %s", r, x->keys[k]);
        check(what, name, solver, g.row_x[r * 8 + var_idx(nm, x->keys[k])], x->vals[k]->num,
              rtol, atol);
      }
      const int len = nm->n_y + n_derived_of(nm);
      memset(cot + off, 0, (size_t)len * sizeof(double));
      const JVal *c = cots->vals[r];
      for (int k = 0; k < c->n; k++) {
        const int slot = cot_slot(nm, c->keys[k]);
        any_derived |= slot >= nm->n_y;
        cot[off + slot] = c->vals[k]->num;
      }
      off += (size_t)len;
    }
    if ((int)off != ot_tape_cot_len(tape)) {
      printf("FAIL %s [solver %d]: cotangent length %d, tape says %d\n", name, solver, (int)off,
             ot_tape_cot_len(tape));
      failures++;
    }
    double grad[16], lam[64], grad2[16], lam2[64];
    rc = ot_backward(tape, cot, grad, lam);
    if (want_bw) {
      const int ok = strcmp(want_bw, "unsupported") == 0 ? rc == OT_UNSUPPORTED
                     : rc < 0 && ot_tape_failed_node(tape) == (int)jnum(jget(bw, "node"), -9);
      if (!ok) {
        printf("FAIL %s [solver %d]: ot_backward returned %d (failed node %d), expected %s\n",
               name, solver, rc, ot_tape_failed_node(tape), want_bw);
        failures++;
      }
      ot_tape_free(tape);
      if (failures == before) printf("ok   %s [solver %d]\n", name, solver);
      continue;
    }
    if (rc != 0) {
      printf("FAIL %s [solver %d]: ot_backward returned %d\n", name, solver, rc);
      failures++;
      ot_tape_free(tape);
      continue;
    }
    const JVal *eg = jget(exp, "gradient"), *el = jget(exp, "root_lambda");
    char what[128];
    for (int q = 0; q < n_wrt; q++) {
      snprintf(what, sizeof what, "dL/d%s", wrt->vals[q]->str);
      check(what, name, solver, grad[q], jnum(jget(eg, wrt->vals[q]->str), NAN), rtol, atol);
    }
    for (int i = 0; i < el->n; i++) {
      const Names *nm = &ms.nm[root_model[i]];
      const JVal *li = el->vals[i];
      for (int k = 0; k < li->n; k++) {
        snprintf(what, sizeof what, "root %d λ %s", i, li->keys[k]);
        check(what, name, solver, lam[root_off[i] + var_idx(nm, li->keys[k])], li->vals[k]->num,
              rtol, atol);
      }
    }
    /* a second backward over the same tape: the same */
    rc = ot_backward(tape, cot, grad2, lam2);
    int same = rc == 0;
    for (int q = 0; q < n_wrt; q++) same &= grad2[q] == grad[q];
    for (size_t i = 0; i < root_off[roots->n]; i++) same &= lam2[i] == lam[i];
    if (!same) {
      printf("FAIL %s [solver %d]: a second ot_backward differs\n", name, solver);
      failures++;
    }
    const double bytes = ot_tape_bytes(tape);
    ot_tape_free(tape);
    /* cotangent^T S of the forward-sensitivity run is the same gradient (no derived
     * cotangents: S alone carries it, moving boundaries' shifts included) */
    if (!any_derived && n_wrt > 0) {
      static Got f;
      memset(&f, 0, sizeof f);
      f.ms = &ms, f.op_model = w.op_model, f.end_model = w.end_model, f.n_wrt = n_wrt;
      OtSink fs = {&f, on_row, on_node, NULL};
      OtOptions fo = opt;
      if (ot_run(ms.M, ms.n, &F, &start, &fo, &fs) == 0 && f.n_rows == g.n_rows) {
        size_t o2 = 0;
        for (int q = 0; q < n_wrt; q++) {
          double s = 0.0;
          o2 = 0;
          for (int r = 0; r < f.n_rows; r++) {
            const Names *nm = &ms.nm[w.op_model[f.row_op[r]]];
            for (int i = 0; i < nm->n_y; i++)
              s += cot[o2 + i] * f.row_S[r * 64 + q * nm->n_y + i];
            o2 += (size_t)(nm->n_y + n_derived_of(nm));
          }
          snprintf(what, sizeof what, "cotangent^T S d%s", wrt->vals[q]->str);
          check(what, name, solver, grad[q], s, solver == 0 ? 1e-5 : 1e-4, 1e-7);
        }
      } else {
        printf("FAIL %s [solver %d]: the forward-sensitivity run failed\n", name, solver);
        failures++;
      }
    }
    /* the recompute mode: a limit just under the tapes' total (their buffers' capacity:
     * one op may still fit by growing to its exact need) */
    if (bytes > 0) {
      static Got g2;
      memset(&g2, 0, sizeof g2);
      g2.ms = &ms, g2.op_model = w.op_model, g2.end_model = w.end_model;
      OtSink sink2 = {&g2, on_row, on_node, NULL};
      opt.max_tape_bytes = bytes * 0.999;
      rc = ot_run_taped(ms.M, ms.n, &T, &start, &opt, &sink2, &tape);
      const int rc2 = rc == 0 ? ot_backward(tape, cot, grad2, lam2) : rc;
      if (rc == 0 && ot_tape_recomputes(tape)) recomputed = 1;
      if (rc2 == 0) {
        same = 1;
        for (int q = 0; q < n_wrt; q++) same &= grad2[q] == grad[q];
        for (size_t i = 0; i < root_off[roots->n]; i++) same &= lam2[i] == lam[i];
        if (!same) {
          printf("FAIL %s [solver %d]: the recompute mode differs\n", name, solver);
          failures++;
        }
      } else if (rc2 != OT_TAPE_TOO_LARGE) {
        printf("FAIL %s [solver %d]: under a smaller limit: %d\n", name, solver, rc2);
        failures++;
      }
      ot_tape_free(tape);
      /* one op over the limit alone */
      opt.max_tape_bytes = 1.0;
      rc = ot_run_taped(ms.M, ms.n, &T, &start, &opt, &sink2, &tape);
      if (rc != 0 || ot_backward(tape, cot, grad2, lam2) != OT_TAPE_TOO_LARGE) {
        printf("FAIL %s [solver %d]: a 1-byte limit isn't OT_TAPE_TOO_LARGE\n", name, solver);
        failures++;
      }
      ot_tape_free(tape);
    }
    if (si == 0) {
      /* the flat entry point: the same gradient */
      int h[MAX_MODELS];
      for (int m = 0; m < ms.n; m++) {
        const OtModel *M = &ms.M[m];
        intptr_t fns[8], grads[8];
        for (int f = 0; f < M->n_fns; f++) {
          fns[f] = (intptr_t)M->fns[f].fn;
          grads[f] = (intptr_t)M->fns[f].grad;
        }
        h[m] = ot_model_add(M->n_y, M->n_pars, (intptr_t)M->rhs, (intptr_t)M->jac, M->n_dir_p,
                            M->dir_par, (intptr_t)M->aug_direct, (intptr_t)M->aug_general,
                            M->n_link, M->link, M->n_fns, fns, grads, M->n_derived,
                            (intptr_t)M->derived, (intptr_t)M->derived_grad);
        ot_model_set_vjp(h[m], (intptr_t)M->vjp);
        ot_model_set_derived_dt(h[m], (intptr_t)M->derived_dt);
      }
      static double fx[64], fp[64], fP[512];
      int tid = -1;
      int ix = 0, ip = 0;
      for (int i = 0; i < roots->n; i++) {
        const Names *nm = &ms.nm[root_model[i]];
        memcpy(fx + ix, rx[i], (size_t)nm->n_y * sizeof(double));
        memcpy(fp + ip, rp[i], (size_t)nm->n_pars * sizeof(double));
        memcpy(fP + ip * n_wrt, rP[i], (size_t)nm->n_pars * n_wrt * sizeof(double));
        ix += nm->n_y;
        ip += nm->n_pars;
      }
      rc = ot_run_tree_taped(ms.n, h, w.n_nodes, w.parent, w.model, w.flags, w.op_start,
                             w.op_count, w.n_ops, w.op_code, w.op_flags, w.op_tau, w.op_iarg,
                             w.op_darg, w.n_iargs, w.iargs, w.n_dargs, w.dargs, fx, fp, fP, NULL,
                             solver, opt.rtol, opt.atol, 0, n_wrt, 0.0, &tid);
      same = rc == 0 && tid >= 0 && ot_result_rows() == g.n_rows &&
             ot_tape_cot_len_flat(tid) == (int)off && ot_backward_flat(tid, cot, grad2, lam2) == 0;
      for (int q = 0; same && q < n_wrt; q++) same &= grad2[q] == grad[q];
      for (size_t i = 0; same && i < root_off[roots->n]; i++) same &= lam2[i] == lam[i];
      ot_result_free();
      /* removing one of its handles frees the tape it borrows from */
      for (int m = 0; m < ms.n; m++) ot_model_remove(h[m]);
      same &= ot_backward_flat(tid, cot, grad2, lam2) == OT_BAD_TREE;
      if (!same) {
        printf("FAIL %s: ot_run_tree_taped differs from ot_run_taped (rc %d)\n", name, rc);
        failures++;
      }
    }
    if (failures == before) printf("ok   %s [solver %d]\n", name, solver);
  }
  g_recomputed += recomputed;
  jfree(v);
}

/* Runs every adjoint vector in dir (sorted); their count. */
static int run_adjoint_dir(const char *dir) {
  DIR *d = opendir(dir);
  if (!d) return 0;
  char *files[64];
  int n = 0;
  struct dirent *e;
  while ((e = readdir(d)) && n < 64) {
    const size_t len = strlen(e->d_name);
    if (len > 5 && strcmp(e->d_name + len - 5, ".json") == 0) {
      files[n] = (char *)malloc(strlen(dir) + len + 2);
      sprintf(files[n++], "%s/%s", dir, e->d_name);
    }
  }
  closedir(d);
  qsort(files, (size_t)n, sizeof files[0], cmp);
  for (int i = 0; i < n; i++) {
    run_adjoint_vector(files[i]);
    free(files[i]);
  }
  if (n > 0 && g_recomputed == 0) {
    printf("FAIL adjoint vectors: none exercised the recompute mode\n");
    failures++;
  }
  return n;
}

/* Taped runs reject what they can't differentiate (OT_UNSUPPORTED): an explicit solver, a
 * tree with some INTEGRATE untaped (all or none), a model without vjp; ot_run takes no
 * OT_FLAG_TAPE. */
static void test_taped_checks(void) {
  OtModel M;
  const int dir[1] = {0};
  conformance_model("decay", 1, dir, &M);
  const int parent[1] = {-1}, model[1] = {0}, flags[1] = {OT_NODE_RECORD}, start[1] = {0},
            count[3] = {3};
  const int code[3] = {OT_RESTART, OT_INTEGRATE, OT_INTEGRATE};
  int op_flags[3] = {0, OT_FLAG_TAPE, OT_FLAG_TAPE};
  const int iarg[3] = {0, 0, 1}, darg[3] = {0, 0, 1}, iargs[2] = {0, 0};
  const double dargs[2] = {1.0, 2.0};
  OtTree T = {1, parent, model, flags, start, count, 3, code, op_flags, NULL, iarg, darg,
              2, iargs, 2, dargs};
  double x[1] = {1.0}, p[3] = {0.5, 2.0, 0.0};
  OtState st = {x, p, NULL, NULL, 0.0, 0.0};
  OtStart s0 = {1, &st};
  OtOptions opt = {SOLVER_RADAU5, 1e-8, 1e-10, 0, 1, 0.0};
  OtTape *tape = NULL;
  struct {
    const char *what;
    int want;
  } cases[5] = {{"taped", 0},
                {"DOP853", OT_UNSUPPORTED},
                {"mixed flags", OT_UNSUPPORTED},
                {"no vjp", OT_UNSUPPORTED},
                {"ot_run with flags", OT_UNSUPPORTED}};
  for (int c = 0; c < 5; c++) {
    OtModel N = M;
    opt.solver_id = c == 1 ? SOLVER_DOP853 : SOLVER_RADAU5;
    op_flags[2] = c == 2 ? 0 : OT_FLAG_TAPE;
    if (c == 3) N.vjp = NULL;
    const int rc = c == 4 ? ot_run(&N, 1, &T, &s0, &opt, NULL)
                          : ot_run_taped(&N, 1, &T, &s0, &opt, NULL, &tape);
    ot_tape_free(tape);
    tape = NULL;
    if (rc != cases[c].want) {
      printf("FAIL taped checks (%s): %d, expected %d\n", cases[c].what, rc, cases[c].want);
      failures++;
    } else {
      printf("ok   taped checks (%s)\n", cases[c].what);
    }
  }
}

/* op_tau's block is 3 n_wrt finite doubles inside dargs. */
static void test_tau_block(void) {
  OtModel M;
  const int dir[1] = {0};
  conformance_model("decay", 1, dir, &M);
  const int parent[1] = {-1}, model[1] = {0}, flags[1] = {OT_NODE_RECORD}, start[1] = {0},
            count[1] = {3}, code[3] = {OT_RESTART, OT_INTEGRATE, OT_EMIT};
  const int tau[3] = {-1, 2, -1}, iarg[3] = {0, 0, 1}, darg[3] = {0, 0, 5}, iargs[1] = {1};
  double dargs[6] = {1.0, 1.0, 0.1, 0.2, 0.3, NAN};
  double x[1] = {1.0}, p[3] = {0.5, 2.0, 0.0}, S[1] = {0.0}, P[3] = {1.0, 0.0, 0.0};
  OtState st = {x, p, S, P, 0.0, 0.0};
  OtStart s0 = {1, &st};
  OtOptions opt = {SOLVER_RADAU5, 1e-8, 1e-10, 0, 1, 0.0};
  const char *what[4] = {"3 n_wrt doubles", "a non-finite dO", "2 n_wrt doubles", "n_wrt = 0"};
  for (int c = 0; c < 4; c++) {
    dargs[4] = c == 1 ? INFINITY : 0.3;
    opt.n_wrt = c == 3 ? 0 : 1;
    /* case 2: the block ends with dargs, one double short */
    const int at[3] = {-1, c == 2 ? 4 : 2, -1};
    OtTree T = {1, parent, model, flags, start, count, 3, code, NULL, c == 2 ? at : tau,
                iarg, darg, 1, iargs, 6, dargs};
    const int rc = ot_run(&M, 1, &T, &s0, &opt, NULL), want = c == 1 || c == 2 ? OT_BAD_TREE : 0;
    if (rc != want) failures++;
    printf("%s tau block (%s): %d\n", rc == want ? "ok  " : "FAIL", what[c], rc);
  }
}

/* h = x sqrt(t): ∂h/∂t is infinite at a run's start. */
static void root_der(int n, double t, double *y, double *o, double *p) {
  (void)n, (void)p;
  o[0] = y[0] * sqrt(t);
}
static void root_der_g(int n, double t, double *y, double *g, double *p) {
  (void)n, (void)y, (void)p;
  g[0] = sqrt(t);
  g[1] = g[2] = g[3] = 0.0;
}
static void root_der_dt(int n, double t, double *y, double *o, double *p) {
  (void)n, (void)p;
  o[0] = 0.5 * y[0] / sqrt(t);
}

/* x' = -k x from 1, θ = (k, q): only q moves the offset (dO = 1). A weighted row at t = 0
 * is infinite for q only; with dO = 0 for neither. */
static void test_singular_derived_dt(void) {
  OtModel M;
  const int dir[2] = {0, 2};
  conformance_model("decay", 2, dir, &M);
  M.n_derived = 1;
  M.derived = root_der;
  M.derived_grad = root_der_g;
  M.derived_dt = root_der_dt;
  const int parent[1] = {-1}, model[1] = {0}, flags[1] = {OT_NODE_RECORD}, start[1] = {0},
            count[1] = {3}, code[3] = {OT_RESTART, OT_INTEGRATE, OT_EMIT};
  const int op_flags[3] = {0, OT_FLAG_TAPE, 0}, tau[3] = {-1, 3, -1}, iarg[3] = {0, 0, 1},
            darg[3] = {0, 0, 9}, iargs[1] = {2};
  double dargs[10] = {1.0, 0.0, 1.0, 0, 0, 0, 0, 0, 1.0, NAN};
  double x[1] = {1.0}, p[3] = {0.8, 2.0, 0.0}, P[6] = {1.0, 0, 0, 0, 0, 1.0};
  OtState st = {x, p, NULL, P, 0.0, 0.0};
  OtStart s0 = {1, &st};
  OtOptions opt = {SOLVER_RADAU5, 1e-10, 1e-12, 0, 2, 0.0};
  const double ex = exp(-0.8);
  for (int c = 0; c < 2; c++) {
    /* rows (x, h) at 0 and 1: cotangent of h at 1 only with dO = 1, at 0 and 1 with dO = 0 */
    dargs[8] = c == 0 ? 1.0 : 0.0;
    const double cot[4] = {0.0, c == 0 ? 0.0 : 1.0, 0.0, 1.0};
    OtTree T = {1, parent, model, flags, start, count, 3, code, op_flags, tau, iarg, darg,
                1, iargs, 10, dargs};
    OtTape *tape = NULL;
    double g[2] = {0.0, 0.0}, lam[1];
    int rc = ot_run_taped(&M, 1, &T, &s0, &opt, NULL, &tape);
    if (rc == 0) rc = ot_backward(tape, cot, g, lam);
    ot_tape_free(tape);
    /* h(1) = e^-k: dh/dk = -e^-k, -(f sqrt(t) + x / (2 sqrt(t))) dO = (k - 1/2) e^-k dO */
    const int ok = rc == 0 && fabs(g[0] + ex) < 1e-7 && fabs(g[1] - 0.3 * ex * dargs[8]) < 1e-7;
    if (!ok) failures++;
    printf("%s infinite dh/dt at a run's start (dO = %g): rc %d, %g, %g\n", ok ? "ok  " : "FAIL",
           dargs[8], rc, g[0], g[1]);
  }
}

/* x' = v - K x, y' = K x - r (y - z), z' = r (y - z) - d z with a fast K: J's pivots go down to
 * about d / K, yet x = v / K, z = v / d, y = z + v / r is unique. p = (v, K, d, r), θ = (v, d). */
static void fast_rhs(int n, double t, double *y, double *f, double *p) {
  (void)n, (void)t;
  const double ex = p[3] * (y[1] - y[2]);
  f[0] = p[0] - p[1] * y[0];
  f[1] = p[1] * y[0] - ex;
  f[2] = ex - p[2] * y[2];
}
static void fast_jac(int n, double t, double *y, double *J, double *p) {
  (void)n, (void)t, (void)y;
  const double col[9] = {-p[1], p[1], 0, 0, -p[3], p[3], 0, p[3], -p[3] - p[2]};
  memcpy(J, col, sizeof col);
}
static void fast_aug(int n, double t, double *z, double *f, double *p) {
  fast_rhs(3, t, z, f, p);
  for (int j = 1; j < n / 3; j++) {
    const double *s = z + 3 * j, ex = p[3] * (s[1] - s[2]);
    f[3 * j] = -p[1] * s[0] + (j == 1 ? 1.0 : 0.0);
    f[3 * j + 1] = p[1] * s[0] - ex;
    f[3 * j + 2] = ex - p[2] * s[2] - (j == 2 ? z[2] : 0.0);
  }
}
static void fast_vjp(int n, double t, double *y, double *lam, double *p, double *gx, double *gp) {
  (void)n, (void)t;
  gx[0] = p[1] * (lam[0] - lam[1]);
  gx[1] = p[3] * (lam[1] - lam[2]);
  gx[2] = p[3] * (lam[2] - lam[1]) + p[2] * lam[2];
  gp[0] = -lam[0];
  gp[1] = y[0] * (lam[0] - lam[1]);
  gp[2] = y[2] * lam[2];
  gp[3] = (y[1] - y[2]) * (lam[1] - lam[2]);
}

static double g_fast_S[6];
static int g_fast_status;
static int fast_row(void *ctx, int node, int op, double t_out, double t_local, const double *x,
                    const double *S, const double *p, const double *P) {
  (void)ctx, (void)node, (void)op, (void)t_out, (void)t_local, (void)x, (void)p, (void)P;
  if (S) memcpy(g_fast_S, S, sizeof g_fast_S);
  return 0;
}
static int fast_node(void *ctx, int node, int status, const OtState *st) {
  (void)ctx, (void)node, (void)st;
  g_fast_status = status;
  return 0;
}

/* OT_SS_SENS_IFT and its adjoint of a badly scaled, regular [J; L]; with a negligible column
 * it stays singular (which steady state is then up to the way there). */
static void test_steady_scaling(void) {
  static const int dir[2] = {0, 2};
  OtModel M;
  memset(&M, 0, sizeof M);
  M.n_y = 3;
  M.n_pars = 4;
  M.rhs = fast_rhs;
  M.jac = fast_jac;
  M.n_dir_p = 2;
  M.dir_par = dir;
  M.aug_direct = M.aug_general = fast_aug;
  M.vjp = fast_vjp;
  const int parent[1] = {-1}, model[1] = {0}, flags[1] = {OT_NODE_RECORD}, start[1] = {0},
            count[1] = {2}, code[2] = {OT_STEADY, OT_EMIT}, plain[2] = {0, 0}, taped[2] = {OT_FLAG_TAPE, 0},
            tau[2] = {-1, -1}, iarg[2] = {0, 5}, darg[2] = {0, 2},
            iargs[5] = {OT_SS_RHS, 0, OT_SS_SENS_IFT, 1, 0};
  double dargs[3] = {1e-6, 1000.0, NAN};
  const OtTree T = {1, parent, model, flags, start, count, 2, code, plain, tau, iarg, darg,
                    5, iargs, 3, dargs};
  OtTree Tt = T;
  Tt.op_flags = taped;
  const OtOptions opt = {SOLVER_RADAU5, 1e-10, 1e-12, 0, 2, 0.0};
  const OtSink sink = {NULL, fast_row, fast_node, NULL};
  for (int c = 0; c < 2; c++) {
    const double v = 2.0, K = 1e10, d = 1e-3, r = c == 0 ? 100.0 : 1e-5;
    double x[3] = {v / K, v / d + v / r, v / d}, p[4] = {v, K, d, r}, S0[6] = {0};
    double P[8] = {1, 0, 0, 0, 0, 0, 1, 0};
    OtState st = {x, p, S0, P, 0.0, 0.0};
    const OtStart s0 = {1, &st};
    memset(g_fast_S, 0, sizeof g_fast_S);
    g_fast_status = 99;
    int rc = ot_run(&M, 1, &T, &s0, &opt, &sink);
    const double want[2] = {1.0 / d, -v / (d * d)}, cot[3] = {0.0, 0.0, 1.0};
    double g[2] = {0.0, 0.0}, lam[3];
    OtTape *tape = NULL;
    int back = ot_run_taped(&M, 1, &Tt, &s0, &opt, NULL, &tape);
    if (back == 0) back = ot_backward(tape, cot, g, lam);
    ot_tape_free(tape);
    int ok = rc == 0;
    if (c == 0) {
      ok &= g_fast_status == OT_OK && back == 0 && close_to(g_fast_S[0], 1.0 / K, 1e-9, 0.0);
      for (int q = 0; q < 2; q++)
        ok &= close_to(g_fast_S[3 * q + 2], want[q], 1e-9, 0.0) && close_to(g[q], want[q], 1e-9, 0.0);
    } else {
      ok &= g_fast_status == OT_SINGULAR && back == OT_SINGULAR;
    }
    if (!ok) failures++;
    printf("%s steady sensitivities, exchange / fast rate %g: rc %d, status %d, adjoint %d, dz %g, %g; %g, %g\n",
           ok ? "ok  " : "FAIL", r / K, rc, g_fast_status, back, g_fast_S[2], g_fast_S[5], g[0], g[1]);
  }
}

/* ------------------------------------------------------------------ */
/* Flat tapes: several live, addressed by id, under a global budget     */
/* ------------------------------------------------------------------ */
static OtModel g_flat_decay;

static int flat_decay_handle(void) {
  const OtModel *M = &g_flat_decay;
  intptr_t fns[8], grads[8];
  for (int f = 0; f < M->n_fns; f++) {
    fns[f] = (intptr_t)M->fns[f].fn;
    grads[f] = (intptr_t)M->fns[f].grad;
  }
  const int h = ot_model_add(M->n_y, M->n_pars, (intptr_t)M->rhs, (intptr_t)M->jac, M->n_dir_p,
                             M->dir_par, (intptr_t)M->aug_direct, (intptr_t)M->aug_general,
                             M->n_link, M->link, M->n_fns, fns, grads, M->n_derived,
                             (intptr_t)M->derived, (intptr_t)M->derived_grad);
  ot_model_set_vjp(h, (intptr_t)M->vjp);
  return h;
}

/* op_tau's dO with a state target, refused with a derived one (its ∂h/∂t is missing). */
static void test_tree_fit_offset(void) {
  const int dir0[1] = {0};
  conformance_model("decay", 1, dir0, &g_flat_decay);
  int h = flat_decay_handle();
  int code[3] = {OT_RESTART, OT_INTEGRATE, OT_EMIT}, tau[3] = {-1, 2, -1};
  int iargs[1] = {1}, iarg[3] = {0, 0, 1}, darg[3] = {0, 0, 5};
  double dargs[6] = {1.0, 1.0, 0.0, 0.0, 0.5, NAN};
  int start[1] = {0}, count[1] = {3}, parent[1] = {-1}, model[1] = {0};
  double rx[1] = {2.0}, rp[3] = {0.7, 2.0, 0.0}, th0[1] = {0.7}, sc[1] = {1.0}, data[1] = {1.0};
  int ti[1] = {0}, lg[1] = {0}, tidx[1] = {0}, off[1] = {0}, n[1] = {1};
  for (int c = 0; c < 3; c++) {
    int kind[1] = {c == 0 ? TARGET_STATE : TARGET_DERIVED};
    if (c == 2) dargs[4] = 0.0;
    const int rc = jacobian_init_tree(1, &h, 1, parent, model, start, count, 3, code, NULL, tau,
                                      iarg, darg, 1, iargs, 6, dargs, rx, rp, 1, th0, ti, lg, 1,
                                      kind, tidx, sc, off, n, 1, data, SOLVER_RADAU5, 1e-10, 1e-12,
                                      -1.0, 0);
    tree_fit_check(c == 0   ? "tree fit offset: a state target"
                   : c == 1 ? "tree fit offset: refused with a derived target"
                            : "tree fit offset: a derived target without dO",
                   rc == (c == 1 ? -3 : 0));
    if (rc == 0 && c == 0) {
      /* x(T - O): dx/dk = -t x, minus f dO = +k x dO */
      const double x = 2.0 * exp(-0.7);
      double J[1];
      jacobian_get_jacobian(J);
      tree_fit_check("tree fit offset: Jacobian", fabs(J[0] - (-x + 0.7 * x * 0.5)) < 1e-7);
    }
    if (rc == 0) jacobian_free();
  }
  ot_model_remove(h);
}

/* decay x' = -k x from x = 1 on handle h: rows (x, kx) at 0.25, 0.5, 1, 2, 3; d/dk. */
static int flat_decay_run(int h, double k, double max_tape_bytes, int *id) {
  static const int parent[1] = {-1}, model[1] = {0}, flags[1] = {OT_NODE_RECORD},
                   start[1] = {0}, count[1] = {4};
  static const int code[4] = {OT_RESTART, OT_INTEGRATE, OT_INTEGRATE, OT_EMIT};
  static const int op_flags[4] = {0, OT_FLAG_TAPE, OT_FLAG_TAPE, 0};
  static const int iarg[4] = {0, 0, 1, 0}, darg[4] = {0, 0, 4, 7}, iargs[2] = {3, 2};
  static const double dargs[8] = {1.0, 0.25, 0.5, 1.0, 3.0, 2.0, 3.0, 0.0};
  const double x[1] = {1.0}, p[3] = {k, 1.0, 0.0}, P[3] = {1.0, 0.0, 0.0};
  return ot_run_tree_taped(1, &h, 1, parent, model, flags, start, count, 4, code, op_flags, NULL,
                           iarg, darg, 2, iargs, 8, dargs, x, p, P, NULL, SOLVER_RADAU5, 1e-8,
                           1e-10, 0, 1, max_tape_bytes, id);
}

/* The backward of tape id with cotangents 1, 2, ...: 0 or its code. */
static int flat_decay_backward(int id, double *grad, double *lam) {
  double cot[64];
  const int n = ot_tape_cot_len_flat(id);
  for (int i = 0; i < n && i < 64; i++) cot[i] = 1.0 + i;
  return n > 64 ? -1 : ot_backward_flat(id, cot, grad, lam);
}

static void flat_check(int ok, const char *what) {
  if (ok) {
    printf("ok   flat tapes: %s\n", what);
  } else {
    printf("FAIL flat tapes: %s\n", what);
    failures++;
  }
}

static void test_flat_tapes(void) {
  const int dir[1] = {0};
  conformance_model("decay", 1, dir, &g_flat_decay);
  const double big = 1e9;
  const int ha = flat_decay_handle(), hb = flat_decay_handle();
  /* each alone */
  double ga, la, gb, lb, bytes_a, bytes_b;
  int a = -1, b = -1;
  int ok = flat_decay_run(ha, 0.5, big, &a) == 0 && a >= 0 &&
           ot_tape_cot_len_flat(a) == 10 && flat_decay_backward(a, &ga, &la) == 0;
  bytes_a = ot_tape_bytes_flat(a);
  ot_tape_free_flat(a);
  ok &= flat_decay_run(hb, 0.8, big, &b) == 0 && b > a && flat_decay_backward(b, &gb, &lb) == 0;
  bytes_b = ot_tape_bytes_flat(b);
  ot_tape_free_flat(b);
  ok &= bytes_a > 0 && bytes_b > 0 && ga != 0.0 && gb != 0.0;
  flat_check(ok, "a tape alone");

  /* interrupt.h: the node's status is MXS_INTERRUPTED, forward and backward */
  int status[1] = {0}, stopped = -1;
  mxs_interrupt = 1;
  ok = flat_decay_run(ha, 0.5, big, &stopped) == 0;
  ot_result_get_status(status);
  ok &= status[0] == MXS_INTERRUPTED && ot_tape_failed_node_flat(stopped) == 0;
  mxs_interrupt = 0;
  ot_tape_free_flat(stopped);
  ok &= flat_decay_run(ha, 0.5, big, &a) == 0;
  mxs_interrupt = 1;
  double gi, li;
  ok &= flat_decay_backward(a, &gi, &li) == MXS_INTERRUPTED;
  mxs_interrupt = 0;
  ok &= flat_decay_backward(a, &gi, &li) == 0 && gi == ga && li == la;
  ot_tape_free_flat(a);
  flat_check(ok, "interrupted forward and backward, then a normal one");

  /* interleaved: run A, run B, backward A, backward B */
  double g2, l2;
  ok = flat_decay_run(ha, 0.5, big, &a) == 0 && flat_decay_run(hb, 0.8, big, &b) == 0 && b > a;
  ok &= flat_decay_backward(a, &g2, &l2) == 0 && g2 == ga && l2 == la;
  ok &= flat_decay_backward(b, &g2, &l2) == 0 && g2 == gb && l2 == lb;
  ok &= ot_tape_bytes_flat(a) == bytes_a && ot_tape_bytes_flat(b) == bytes_b;
  flat_check(ok, "two interleaved tapes are bit-equal to each alone");

  /* removing A's handle frees A only */
  ot_model_remove(ha);
  ok = flat_decay_backward(a, &g2, &l2) == OT_BAD_TREE && ot_tape_cot_len_flat(a) == 0;
  ok &= flat_decay_backward(b, &g2, &l2) == 0 && g2 == gb && l2 == lb;
  flat_check(ok, "ot_model_remove frees the tapes of its handle only");

  /* freeing twice, an unknown id: no-ops */
  ot_tape_free_flat(b);
  ot_tape_free_flat(b);
  ot_tape_free_flat(12345);
  ot_tape_free_flat(-1);
  ok = flat_decay_backward(b, &g2, &l2) == OT_BAD_TREE && ot_tape_failed_node_flat(b) == -1 &&
       ot_tape_bytes_flat(b) == 0.0 && ot_tape_cot_len_flat(b) == 0;
  ok &= ot_backward_flat(12345, NULL, &g2, NULL) == OT_BAD_TREE &&
        ot_tape_failed_node_flat(12345) == -1 && ot_tape_bytes_flat(12345) == 0.0 &&
        ot_tape_cot_len_flat(12345) == 0;
  flat_check(ok, "a freed or unknown id");

  /* a failed run (an op over a 1-byte limit) still has its id; no tape: -1 */
  int f = -1, none = 7;
  ok = flat_decay_run(hb, 0.8, 1.0, &f) == 0 && f > b && ot_tape_failed_node_flat(f) == 0 &&
       flat_decay_backward(f, &g2, &l2) == OT_TAPE_TOO_LARGE;
  ot_tape_free_flat(f);
  ok &= flat_decay_run(ha, 0.8, big, &none) == OT_BAD_TREE && none == -1;
  flat_check(ok, "a failed run returns its id, no tape gives -1");

  /* the budget: A holds most of it, B gets the rest and takes the recompute mode */
  const double budget = bytes_a + 0.5 * bytes_b;
  ok = flat_decay_run(hb, 0.5, budget, &a) == 0 && ot_tape_bytes_flat(a) == bytes_a;
  ok &= flat_decay_run(hb, 0.8, budget, &b) == 0 && ot_tape_bytes_flat(b) < bytes_b;
  ok &= flat_decay_backward(b, &g2, &l2) == 0 && fabs(g2 - gb) <= 1e-12 * fabs(gb) &&
        fabs(l2 - lb) <= 1e-12 * fabs(lb);
  ok &= flat_decay_backward(a, &g2, &l2) == 0 && g2 == ga;
  /* freed bytes return to the budget */
  ot_tape_free_flat(a);
  ot_tape_free_flat(b);
  ok &= flat_decay_run(hb, 0.8, budget, &b) == 0 && ot_tape_bytes_flat(b) == bytes_b;
  flat_check(ok, "a global budget: the second tape recomputes, same gradient");

  /* ot_model_clear frees every tape */
  ot_model_clear();
  flat_check(ot_backward_flat(b, NULL, &g2, NULL) == OT_BAD_TREE, "ot_model_clear frees all");
}

int main(void) {
  const char *dir = "tests/conformance";
  DIR *d = opendir(dir);
  if (!d) {
    printf("FAIL no %s\n", dir);
    return 1;
  }
  char *files[256];
  int n = 0;
  struct dirent *e;
  while ((e = readdir(d)) && n < 256) {
    const size_t len = strlen(e->d_name);
    if (len > 5 && strcmp(e->d_name + len - 5, ".json") == 0) {
      files[n] = (char *)malloc(strlen(dir) + len + 2);
      sprintf(files[n++], "%s/%s", dir, e->d_name);
    }
  }
  closedir(d);
  qsort(files, (size_t)n, sizeof files[0], cmp);
  for (int i = 0; i < n; i++) {
    run_vector(files[i]);
    free(files[i]);
  }
  n += run_fit_dir("tests/conformance/fit");
  n += run_adjoint_dir("tests/conformance/adjoint");
  test_tree_fit();
  test_tree_fit_switch();
  test_tree_fit_host();
  test_tree_fit_host_reentrant();
  test_shared_op_range();
  test_taped_checks();
  test_tau_block();
  test_singular_derived_dt();
  test_steady_scaling();
  test_tree_fit_offset();
  test_flat_tapes();
  if (n == 0) {
    printf("FAIL no vectors\n");
    failures++;
  }
  printf("%s: %d failure(s)\n", failures ? "FAILED" : "passed", failures);
  return failures ? 1 : 0;
}
