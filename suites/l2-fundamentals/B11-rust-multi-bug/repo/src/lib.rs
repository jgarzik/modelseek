use std::collections::{HashMap, VecDeque};

pub fn topo_order(nodes: &[&str], deps: &[(&str, &str)]) -> Result<Vec<String>, &'static str> {
    let mut indeg: HashMap<&str, usize> = nodes.iter().map(|&n| (n, 0)).collect();
    let mut adj: HashMap<&str, Vec<&str>> = nodes.iter().map(|&n| (n, Vec::new())).collect();
    for &(a, b) in deps {
        adj.entry(a).or_default().push(b);
        *indeg.entry(b).or_insert(0) += 1;
    }
    let mut q: VecDeque<&str> = indeg.iter().filter(|(_, &d)| d == 0).map(|(&k, _)| k).collect();
    let mut out = Vec::new();
    while let Some(u) = q.pop_front() {
        out.push(u.to_string());
        if let Some(ns) = adj.get(u) {
            for &v in ns {
                let d = indeg.get_mut(v).unwrap();
                *d -= 1;
                if *d == 0 { q.push_back(v); }
            }
        }
    }
    Ok(out)
}
