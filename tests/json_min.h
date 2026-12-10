/* A minimal JSON reader for the tests (conformance vectors): the whole document as a tree.
 * Header-only; no escapes beyond \" \\ \/ \n \t (the vectors use none). */
#ifndef JSON_MIN_H
#define JSON_MIN_H

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef enum { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ } JType;

typedef struct JVal {
  JType type;
  double num; /* J_NUM, J_BOOL (0 / 1) */
  char *str;  /* J_STR */
  int n;      /* J_ARR / J_OBJ entries */
  char **keys;        /* J_OBJ */
  struct JVal **vals; /* J_ARR / J_OBJ */
} JVal;

static void jskip(const char **p) {
  while (**p && isspace((unsigned char)**p)) (*p)++;
}

static JVal *jparse_value(const char **p);

static char *jparse_string(const char **p) {
  if (**p != '"') return NULL;
  (*p)++;
  size_t cap = 16, n = 0;
  char *s = (char *)malloc(cap);
  while (**p && **p != '"') {
    char c = *(*p)++;
    if (c == '\\') {
      c = *(*p)++;
      c = c == 'n' ? '\n' : c == 't' ? '\t' : c;
    }
    if (n + 2 > cap) s = (char *)realloc(s, cap *= 2);
    s[n++] = c;
  }
  if (**p != '"') {
    free(s);
    return NULL;
  }
  (*p)++;
  s[n] = 0;
  return s;
}

static void jpush(JVal *v, char *key, JVal *item) {
  v->vals = (JVal **)realloc(v->vals, (size_t)(v->n + 1) * sizeof(JVal *));
  if (v->type == J_OBJ) v->keys = (char **)realloc(v->keys, (size_t)(v->n + 1) * sizeof(char *));
  if (v->type == J_OBJ) v->keys[v->n] = key;
  v->vals[v->n++] = item;
}

static JVal *jparse_value(const char **p) {
  jskip(p);
  JVal *v = (JVal *)calloc(1, sizeof(JVal));
  if (**p == '{' || **p == '[') {
    const char close = **p == '{' ? '}' : ']';
    v->type = **p == '{' ? J_OBJ : J_ARR;
    (*p)++;
    jskip(p);
    if (**p == close) {
      (*p)++;
      return v;
    }
    for (;;) {
      char *key = NULL;
      jskip(p);
      if (v->type == J_OBJ) {
        if (!(key = jparse_string(p))) return NULL;
        jskip(p);
        if (*(*p)++ != ':') return NULL;
      }
      JVal *item = jparse_value(p);
      if (!item) return NULL;
      jpush(v, key, item);
      jskip(p);
      if (**p == ',') {
        (*p)++;
        continue;
      }
      if (**p == close) {
        (*p)++;
        return v;
      }
      return NULL;
    }
  }
  if (**p == '"') {
    v->type = J_STR;
    v->str = jparse_string(p);
    return v->str ? v : NULL;
  }
  if (strncmp(*p, "null", 4) == 0) {
    *p += 4;
    v->type = J_NULL;
    return v;
  }
  if (strncmp(*p, "true", 4) == 0 || strncmp(*p, "false", 5) == 0) {
    v->type = J_BOOL;
    v->num = **p == 't';
    *p += **p == 't' ? 4 : 5;
    return v;
  }
  if (strncmp(*p, "NaN", 3) == 0) {
    *p += 3;
    v->type = J_NUM;
    v->num = NAN;
    return v;
  }
  char *end;
  v->type = J_NUM;
  v->num = strtod(*p, &end);
  if (end == *p) return NULL;
  *p = end;
  return v;
}

static JVal *jparse_file(const char *path) {
  FILE *f = fopen(path, "rb");
  if (!f) return NULL;
  fseek(f, 0, SEEK_END);
  long len = ftell(f);
  fseek(f, 0, SEEK_SET);
  char *buf = (char *)malloc((size_t)len + 1);
  size_t got = fread(buf, 1, (size_t)len, f);
  fclose(f);
  buf[got] = 0;
  const char *p = buf;
  JVal *v = jparse_value(&p);
  free(buf);
  return v;
}

static void jfree(JVal *v) {
  if (!v) return;
  for (int i = 0; i < v->n; i++) {
    jfree(v->vals[i]);
    if (v->keys) free(v->keys[i]);
  }
  free(v->vals);
  free(v->keys);
  free(v->str);
  free(v);
}

/* Member key of an object, or NULL. */
static JVal *jget(const JVal *v, const char *key) {
  if (!v || v->type != J_OBJ) return NULL;
  for (int i = 0; i < v->n; i++)
    if (strcmp(v->keys[i], key) == 0) return v->vals[i];
  return NULL;
}

static double jnum(const JVal *v, double dflt) {
  return v && (v->type == J_NUM || v->type == J_BOOL) ? v->num : dflt;
}

static const char *jstr(const JVal *v) { return v && v->type == J_STR ? v->str : NULL; }

#endif
