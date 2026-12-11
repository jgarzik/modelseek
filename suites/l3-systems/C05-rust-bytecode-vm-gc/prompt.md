Implement a stack-based bytecode compiler and VM with **first-class lexical closures (shared mutable upvalues)** and a **tracing mark-and-sweep garbage collector** across `src/ast.rs`, `src/gc.rs`, `src/vm.rs`, and `src/lib.rs`.

### Specification
Keep the public API in `src/lib.rs`:
- `Vm::new(gc_threshold: usize) -> Self`
- `Vm::eval(&mut self, expr: &Expr) -> Result<Value, VmError>`
- `Vm::collect_garbage(&mut self) -> usize` (returns number of heap objects reclaimed)
- `Vm::live_objects(&self) -> usize` (returns current count of live allocated heap objects: lists, closures, closed/heap cells)
- `Value`: `Int(i64)`, `Bool(bool)`, `Nil`, `Obj(ObjId)` plus helper `Vm::value_as_int(&self, v: Value) -> Option<i64>` and `Vm::list_to_ints(&self, v: Value) -> Option<Vec<i64>>`.

### Language Semantics (`Expr` in `src/ast.rs`)
- `Int(i64)`, `Bool(bool)`, `Nil`
- `Var(String)` — lexical variable lookup (local -> upvalue -> global; error `VmError::UndefinedVar` if missing)
- `Let { name: String, value: Box<Expr>, body: Box<Expr> }` — binds a new mutable lexical variable `name` in scope for `body`. Note: `let` must support **recursive self-reference** if `value` is a `Lambda` (or allow binding name in scope initialized to `Nil` before evaluating `value` so `let f = fn(n) { ... f(n-1) ... } in f(10)` works!)
- `Assign { name: String, value: Box<Expr> }` — mutates the nearest lexical binding (local, upvalue, or global) and evaluates to the assigned value. Assigning to a name with no lexical binding creates/updates a global; this is the ONLY way globals are created (`Let` never creates globals, even at top level).
- `Seq(Vec<Expr>)` — evaluates expressions in order and returns the last value (or `Nil` if empty).
- `If { cond: Box<Expr>, then_br: Box<Expr>, else_br: Box<Expr> }` — truthy: everything except `Bool(false)` and `Nil`.
- `While { cond: Box<Expr>, body: Box<Expr> }` — loops while `cond` is truthy; evaluates to `Nil`.
- `BinOp { op: Op, left: Box<Expr>, right: Box<Expr> }` — `Add`, `Sub`, `Mul`, `Div` (div-by-zero -> `VmError::Runtime`), `Eq`, `Lt`, `Lte`.
- `Lambda { params: Vec<String>, body: Box<Expr> }` — captures enclosing lexical variables by **shared mutable reference (upvalue)** so:
  - Returning a closure from a function keeps captured variables alive after the enclosing frame exits!
  - Two closures capturing the same local variable share the **exact same mutable cell** (mutation by closure A is visible in closure B!).
  - Multi-level nested closures (grandparent -> parent -> child) capture transitive upvalues properly!
- `Call { callee: Box<Expr>, args: Vec<Expr> }` — calls a closure (arity mismatch -> `VmError::ArityMismatch`; non-callable -> `VmError::NotCallable`).
- `MakeList(Vec<Expr>)` — allocates a mutable heap list object.
- `ListGet { list: Box<Expr>, index: Box<Expr> }` — 0-based read (`VmError::IndexOutOfBounds` if invalid).
- `ListSet { list: Box<Expr>, index: Box<Expr>, value: Box<Expr> }` — 0-based mutation (allows creating **cyclic** list graphs, e.g. `list[0] = list`!).
- `ListLen(Box<Expr>)` — returns `Value::Int(len)`.

### Garbage Collection Requirements
- The GC must run automatically whenever `live_objects() >= gc_threshold` (with `gc_threshold >= 1`) AND on explicit `collect_garbage()`.
- When `eval` returns (successfully or with an error), the operand stack and call frames are empty: only globals remain as roots, so a subsequent `collect_garbage()` reclaims every object not reachable from a global (including an `Obj` returned by the finished `eval`).
- Must trace ALL live roots: VM operand stack, call frames (active closures & locals), globals, open/closed upvalues, and recursively all heap objects reachable from closures (their captured upvalues) and lists (their elements).
- Must reclaim **cyclic** unreachable graphs (e.g. two lists referencing each other, or closures referencing lists referencing closures) so allocating 10,000 temporary cycles in a loop stays strictly bounded in `live_objects()`!
- Must NEVER collect any still-reachable object (even when GC triggers mid-evaluation inside `MakeList`, `Lambda`, `Call`, or deep recursion!).

Verify with `cargo test` (std-only Rust).
