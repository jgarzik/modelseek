`src/lib.rs` implements a deterministic topological sort `pub fn topo_order(nodes: &[&str], deps: &[(&str, &str)]) -> Result<Vec<String>, &'static str>` where `(a, b)` means `a` MUST run BEFORE `b`.
Fix all bugs in `src/lib.rs`:
1. Duplicate edges `(a, b)` must not inflate in-degree and falsely report a cycle.
2. When multiple nodes are ready simultaneously, always pick the lexicographically smallest node name.
3. Cycles (including self-loops and disconnected cycle components) must return `Err("cycle detected")`, and unknown node references in `deps` must return `Err("unknown node")`.
Verify with `cargo test`.
