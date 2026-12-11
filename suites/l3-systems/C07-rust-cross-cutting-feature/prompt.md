Add **tuples** to Tern, the small statically typed scripting language in this repository (std-only Rust crate `tern`).

Read the existing code first. A program goes through the lexer, parser, checker, and then either the tree-walking interpreter or the bytecode compiler and VM. Separate code handles the formatter (`format_source`), the AST dump (`dump_source`), the disassembler (`disasm_source`) and the REPL. Tuples have to work in **every** one of these. Both backends must give identical output and errors. Keep all existing behaviour, public APIs and output formats unless this spec changes them. The existing tests in `tests/` must keep passing. Don't edit them; add new tests if you like.

## 1. Syntax

**Tuple expressions.** `(e1, e2, ..., en)` with n >= 2, or `(e,)` for a 1-tuple. A trailing comma is allowed (`(1, 2,)` is the same as `(1, 2)`). Without a comma, parentheses only group: `(e)` is just `e`. `()` is still an error: `parse error at 1:10: expected expression, found ')'` for `let x = ();`. `(1,,)` gives `expected expression, found ','` at the second comma.

**Tuple types.** These can appear in any type annotation (`let`/`var`, parameters, return types, and nested inside `[...]`): `(T1, T2, ...)`, `(T,)`, with an optional trailing comma. `(T)` is just `T`. `()` as a type is `parse error ...: expected type, found ')'`.

**Field access.** `e.N`, where `N` is a decimal integer literal (`t.0`, `t.10`). It is a postfix operator with the same precedence as indexing `a[i]`, so it chains and mixes freely: `t.0.1` means `(t.0).1`, and `a[0].1`, `f(x).0`, `(1, 2).1` and `-t.0` (which means `-(t.0)`) all work. **`t.0.1` must be element 1 of element 0, not a field named by the float `0.1`.** Any digits that directly follow a `.` are a tuple index; `t.1.10` is element 10 of `t.1`. Float literals such as `1.5` and `2.25` keep working everywhere else. `.` is now a token, so `let x = 1.;` gives `parse error at 1:11: expected tuple index, found ';'`. Anything other than an integer literal after `.` gives `expected tuple index, found <token>`, e.g. `found identifier 'x'`. Tuples are immutable: `t.0 = 5;` gives the existing `parse error at L:C: invalid assignment target`.

**Destructuring `let` / `var`.** The left side of `let` and `var` is now a *pattern*:

```
pattern := IDENT | "_" | "(" pattern ")" | "(" pattern "," ")" | "(" pattern ("," pattern)+ [","] ")"
```

`(p)` only groups. `(p,)` is a 1-tuple pattern. `_` is a wildcard: it matches anything, binds nothing and may appear any number of times. This includes `let _ = e;`, which evaluates `e` and discards it, so `_` is never defined as a variable. An optional annotation applies to the whole pattern: `let (a, b): (int, str) = ...;`. Every name bound by `let` is immutable, and every name bound by `var` is mutable. A non-pattern token gives `expected pattern, found <token>`. For example, `let = 3;` gives `parse error at 1:5: expected pattern, found '='`, `let (a, 1) = t;` gives `... expected pattern, found integer 1`, and `let () = 1;` gives `... found ')'`.

## 2. Types and checking

Type display (in error messages, `:type`, dump and the formatter) is `(int, str)`, with a trailing comma only for 1-tuples: `(int,)`. Examples: `[(int, bool)]`, `((int,), [str])`.

- A tuple expression has the tuple of its element types. `e.N` has element N's type.
- `e.N` on a non-tuple: `type error: type <T> is not a tuple`. `N` >= arity: `type error: tuple index N out of range for <T>`. **Both errors are reported at the position of the index digits** N, not at `e`. In `let t = ((1, 2), 3);\nprint(t.0.5);` the error is `type error at 2:11: tuple index 5 out of range for (int, int)`, pointing at the `5`.
- Indexing a tuple with `[...]` is the existing `cannot index into (int, int)` error.
- Tuples support `==` and `!=` (structural, element by element, recursively). Comparing tuples of different types or arity uses the existing message, e.g. `cannot compare (int, int) and (int, int, int)`. `< <= > >=`, arithmetic and the other operators are **not** supported on tuples and give the existing messages, e.g. `operator < not supported for (int, int) and (int, int)`.
- The empty array literal `[]` stays compatible with any array type **at any depth, including inside tuples**. `let e: ([int], int) = ([], 1);`, passing `([], 5)` to a `([str], int)` parameter, `(1, e) == (1, [])` and `[(1, []), (2, [3])]` (type `[(int, [int])]`) are all valid. An un-annotated `let` whose initializer type still contains an unresolved `[]` anywhere, e.g. `let t = ([], 1);` or `let (a, b) = ([], 1);`, gives the existing `cannot infer type of empty array; add a type annotation` error at the initializer.
- Array literal element mismatches, `push`, argument, return and annotation mismatches all use the existing messages with tuple types displayed, e.g. `expected (int, str), found (int, int)`.
- **Patterns.** The initializer is checked first, then the annotation (existing `expected X, found Y` error at the initializer). Then the pattern is matched against the declared type (the annotation if present, otherwise the initializer's type):
  - A name binds the whole value. `_` binds nothing.
  - A tuple pattern with k sub-patterns needs a tuple type with exactly k elements. Otherwise: `type error: pattern expects a tuple of k elements, found <T>`, with `element` singular when k = 1. It is reported at the start of **that** (sub)pattern, i.e. its `(`. `let ((x, y), z) = (1, 2);` gives `type error at 1:6: pattern expects a tuple of 2 elements, found int`.
  - A name bound twice in one pattern: `type error: duplicate binding 'a' in pattern`, reported at the second occurrence. `let (a, (b, a)) = (1, (2, 3));` gives the error at 1:13.

## 3. Runtime

Values print like arrays. Strings are quoted inside tuples, and a 1-tuple has a trailing comma. So `print((1, "a"))` prints `(1, "a")`, `print((5,))` prints `(5,)` and `print(((1, 2.5), [true]))` prints `((1, 2.5), [true])`. `str(t)` returns the same text. Tuple elements are evaluated left to right. A destructuring `let` evaluates its initializer once and then binds left to right. Runtime errors inside tuple expressions keep their usual positions.

## 4. Formatter (`format_source`)

Canonical output: `(a, b)`, `(a,)`, and the same for types and patterns. There is never a trailing comma except on 1-tuples, and there are no redundant parentheses (`((1, 2))` becomes `(1, 2)`, `let (g) = 1;` becomes `let g = 1;`, and `((x,))` as a pattern becomes `(x,)`). Field access binds like indexing. `-(x.0)` becomes `-x.0`, `(a.0)[1]` becomes `a.0[1]`, `(a + b).1` and `(-x).0` keep their parentheses, and `(1 + 2, 3).0` is unchanged. **Exception:** when the base of a field access is an integer literal, it stays parenthesized: `(1).0` (printing `1.0` would read back as a float). `(1.5).0` prints as `1.5.0`. The formatter does not type check. Formatting must stay idempotent and must not change the AST (as seen by `dump_source`).

## 5. AST dump (`dump_source`)

- Tuple expression: `(tuple E1 E2 ...)`
- Field access: `(field E N)`
- In `let`/`var` the name position holds the pattern: a name prints as itself, `_` as `_`, and a tuple pattern as `(ptuple P1 P2 ...)`.
- Types print in display form.

```
(let t (tuple 1 "a"))
(expr (call print (field (field t 0) 1)))
(let (ptuple a (ptuple b _)) t)
(var (ptuple x) (int,) (tuple 1))
(let _ (call print 1))
(fn f ((p (int, [str]))) (bool,) (block (return (tuple true))))
```

## 6. Bytecode / VM (`disasm_source`)

Three new instructions:
- `TUPLE n` pops n values (the first element is deepest) and pushes a tuple, like `ARRAY n`.
- `FIELD i` pops a tuple and pushes element i.
- `UNPACK n` pops an n-tuple and pushes its elements so that **element 0 ends up on top**.

A `let`/`var` compiles its initializer, then the pattern:
- A name allocates a fresh slot (slots are numbered in order of allocation, as today) and emits `STORE slot ; name`.
- `_` emits `POP`.
- A tuple pattern emits `UNPACK k` and then compiles its sub-patterns left to right.

```
let (a, (b,)) = mk(1);      0000  PUSH_INT 1
                            0001  CALL mk 1
                            0002  UNPACK 2
                            0003  STORE 0 ; a
                            0004  UNPACK 1
                            0005  STORE 1 ; b
let _ = 5;                  PUSH_INT 5 / POP
print(mk(2).1.0);           ... CALL mk 1 / FIELD 1 / FIELD 0 / CALL_BUILTIN print 1 / POP
```

## 7. REPL

Tuples work in every REPL path. `:type (1, "a")` prints `(int, str)`, the bare expression `(1, "a")` prints `(1, "a")`, and `let (p, q) = (3, 4);` persists, so `p * q` then prints `12`.

Verify with `cargo test`.
