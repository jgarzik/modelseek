//! Built-in and user-registered filters.
//!
//! A filter receives the piped value and its evaluated arguments and
//! returns a new value or an error message.  `safe`, `escape`/`e` and
//! `default`/`d` need knowledge of the rendering state and are implemented
//! directly by the renderer; everything else lives here.

use crate::data::to_json;
use crate::escape::{strip_tags, url_encode};
use crate::value::Value;
use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;

pub type FilterFn = Rc<dyn Fn(&Value, &[Value]) -> Result<Value, String>>;

/// Filters that keep a safe input safe: they only rearrange or re-case
/// text that has already been escaped.
pub const SAFE_PRESERVING: &[&str] = &["upper", "lower", "capitalize", "title", "trim", "indent", "center"];

#[derive(Clone)]
pub struct FilterRegistry {
    map: HashMap<String, FilterFn>,
}

impl Default for FilterRegistry {
    fn default() -> Self {
        Self::with_builtins()
    }
}

impl FilterRegistry {
    pub fn empty() -> Self {
        FilterRegistry { map: HashMap::new() }
    }

    pub fn with_builtins() -> Self {
        let mut r = Self::empty();
        r.add("upper", |v, _| Ok(text(v)?.to_uppercase().into()));
        r.add("lower", |v, _| Ok(text(v)?.to_lowercase().into()));
        r.add("capitalize", |v, _| Ok(capitalize(&text(v)?).into()));
        r.add("title", |v, _| Ok(title(&text(v)?).into()));
        r.add("trim", |v, _| Ok(text(v)?.trim().to_string().into()));
        r.add("length", length);
        r.add("count", length);
        r.add("join", join);
        r.add("first", |v, _| first_last(v, true));
        r.add("last", |v, _| first_last(v, false));
        r.add("reverse", reverse);
        r.add("sort", sort);
        r.add("unique", unique);
        r.add("replace", replace);
        r.add("truncate", truncate);
        r.add("int", to_int);
        r.add("float", to_float);
        r.add("round", round);
        r.add("abs", abs);
        r.add("string", |v, _| Ok(Value::Str(v.render_string())));
        r.add("list", |v, _| v.iter_items().map(Value::List).ok_or_else(|| cannot("list", v)));
        r.add("wordcount", |v, _| Ok(Value::Int(text(v)?.split_whitespace().count() as i64)));
        r.add("indent", indent);
        r.add("center", center);
        r.add("urlencode", |v, _| Ok(url_encode(&v.render_string()).into()));
        r.add("tojson", |v, _| Ok(Value::Safe(to_json(v))));
        r.add("striptags", |v, _| Ok(strip_tags(&v.render_string()).into()));
        r.add("split", split);
        r.add("batch", batch);
        r.add("sum", sum);
        r.add("min", |v, args| min_max(v, args, Ordering::Less));
        r.add("max", |v, args| min_max(v, args, Ordering::Greater));
        r.add("keys", |v, _| map_of(v).map(|m| Value::List(m.keys().map(|k| Value::Str(k.clone())).collect())));
        r.add("values", |v, _| map_of(v).map(|m| Value::List(m.values().cloned().collect())));
        r.add("items", items);
        r.add("dictsort", items);
        r.add("map", map_attr);
        r.add("selectattr", |v, a| select_attr(v, a, true));
        r.add("rejectattr", |v, a| select_attr(v, a, false));
        r.add("filesizeformat", filesize);
        r
    }

    pub fn add<F>(&mut self, name: &str, f: F)
    where
        F: Fn(&Value, &[Value]) -> Result<Value, String> + 'static,
    {
        self.map.insert(name.to_string(), Rc::new(f));
    }

    pub fn get(&self, name: &str) -> Option<FilterFn> {
        self.map.get(name).cloned()
    }

    pub fn contains(&self, name: &str) -> bool {
        self.map.contains_key(name)
    }

    pub fn names(&self) -> Vec<String> {
        let mut v: Vec<String> = self.map.keys().cloned().collect();
        v.sort();
        v
    }
}

fn cannot(filter: &str, v: &Value) -> String {
    format!("'{}' cannot be applied to a {}", filter, v.type_name())
}

fn text(v: &Value) -> Result<String, String> {
    match v {
        Value::List(_) | Value::Map(_) => Err(format!("expected text, got a {}", v.type_name())),
        other => Ok(other.render_string()),
    }
}

fn arg_int(args: &[Value], i: usize, default: i64) -> Result<i64, String> {
    match args.get(i) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v.as_int().ok_or_else(|| format!("argument {} must be an integer, got a {}", i + 1, v.type_name())),
    }
}

fn arg_str(args: &[Value], i: usize, default: &str) -> String {
    match args.get(i) {
        None | Some(Value::Null) => default.to_string(),
        Some(v) => v.render_string(),
    }
}

fn arg_bool(args: &[Value], i: usize) -> bool {
    args.get(i).map(Value::is_truthy).unwrap_or(false)
}

fn map_of(v: &Value) -> Result<&BTreeMap<String, Value>, String> {
    v.as_map().ok_or_else(|| format!("expected a map, got a {}", v.type_name()))
}

fn seq(v: &Value, filter: &str) -> Result<Vec<Value>, String> {
    v.iter_items().ok_or_else(|| cannot(filter, v))
}

fn capitalize(s: &str) -> String {
    let mut chars = s.chars();
    match chars.next() {
        Some(c) => c.to_uppercase().collect::<String>() + &chars.as_str().to_lowercase(),
        None => String::new(),
    }
}

fn title(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut at_start = true;
    for c in s.chars() {
        if c.is_alphanumeric() {
            if at_start {
                out.extend(c.to_uppercase());
            } else {
                out.extend(c.to_lowercase());
            }
            at_start = false;
        } else {
            out.push(c);
            at_start = c != '\'';
        }
    }
    out
}

fn length(v: &Value, _: &[Value]) -> Result<Value, String> {
    v.len().map(|n| Value::Int(n as i64)).ok_or_else(|| cannot("length", v))
}

fn join(v: &Value, args: &[Value]) -> Result<Value, String> {
    let sep = arg_str(args, 0, "");
    let items = seq(v, "join")?;
    let attr = args.get(1).and_then(|a| a.as_str().map(str::to_string));
    let parts: Vec<String> = items
        .iter()
        .map(|item| match &attr {
            Some(a) => item.get_attr(a).unwrap_or_default().render_string(),
            None => item.render_string(),
        })
        .collect();
    Ok(Value::Str(parts.join(&sep)))
}

fn first_last(v: &Value, first: bool) -> Result<Value, String> {
    let items = seq(v, if first { "first" } else { "last" })?;
    let item = if first { items.first() } else { items.last() };
    Ok(item.cloned().unwrap_or_default())
}

fn reverse(v: &Value, _: &[Value]) -> Result<Value, String> {
    match v {
        Value::Str(s) => Ok(Value::Str(s.chars().rev().collect())),
        Value::Safe(s) => Ok(Value::Safe(s.chars().rev().collect())),
        other => {
            let mut items = seq(other, "reverse")?;
            items.reverse();
            Ok(Value::List(items))
        }
    }
}

fn sort_key(v: &Value, attr: Option<&str>) -> Value {
    match attr {
        Some(a) => a.split('.').fold(v.clone(), |acc, part| acc.get_attr(part).unwrap_or_default()),
        None => v.clone(),
    }
}

fn sort(v: &Value, args: &[Value]) -> Result<Value, String> {
    let mut items = seq(v, "sort")?;
    let reverse = arg_bool(args, 0);
    let attr = args.get(1).and_then(Value::as_str).map(str::to_string);
    let mut err = None;
    items.sort_by(|a, b| {
        let (ka, kb) = (sort_key(a, attr.as_deref()), sort_key(b, attr.as_deref()));
        match ka.compare(&kb) {
            Some(o) => o,
            None => {
                err = Some(format!("cannot compare {} with {}", ka.type_name(), kb.type_name()));
                Ordering::Equal
            }
        }
    });
    if let Some(e) = err {
        return Err(e);
    }
    if reverse {
        items.reverse();
    }
    Ok(Value::List(items))
}

fn unique(v: &Value, _: &[Value]) -> Result<Value, String> {
    let mut out: Vec<Value> = Vec::new();
    for item in seq(v, "unique")? {
        if !out.iter().any(|o| o.loose_eq(&item)) {
            out.push(item);
        }
    }
    Ok(Value::List(out))
}

fn replace(v: &Value, args: &[Value]) -> Result<Value, String> {
    if args.len() < 2 {
        return Err("'replace' needs two arguments".into());
    }
    let s = text(v)?;
    let old = args[0].render_string();
    let new = args[1].render_string();
    let count = arg_int(args, 2, -1)?;
    if old.is_empty() {
        return Ok(Value::Str(s));
    }
    let out = if count < 0 { s.replace(&old, &new) } else { s.replacen(&old, &new, count as usize) };
    Ok(Value::Str(out))
}

fn truncate(v: &Value, args: &[Value]) -> Result<Value, String> {
    let s = text(v)?;
    let length = arg_int(args, 0, 255)?.max(0) as usize;
    let end = arg_str(args, 1, "...");
    if s.chars().count() <= length {
        return Ok(Value::Str(s));
    }
    let keep = length.saturating_sub(end.chars().count());
    let mut out: String = s.chars().take(keep).collect();
    // Prefer to break at a word boundary when one exists in the kept text.
    if let Some(idx) = out.rfind(' ') {
        if idx > 0 {
            out.truncate(idx);
        }
    }
    out.push_str(&end);
    Ok(Value::Str(out))
}

fn to_int(v: &Value, args: &[Value]) -> Result<Value, String> {
    let default = arg_int(args, 0, 0)?;
    Ok(Value::Int(match v {
        Value::Int(i) => *i,
        Value::Float(f) => f.trunc() as i64,
        Value::Bool(b) => *b as i64,
        Value::Str(s) | Value::Safe(s) => {
            let t = s.trim();
            t.parse::<i64>().ok().or_else(|| t.parse::<f64>().ok().map(|f| f.trunc() as i64)).unwrap_or(default)
        }
        _ => default,
    }))
}

fn to_float(v: &Value, _: &[Value]) -> Result<Value, String> {
    Ok(Value::Float(match v {
        Value::Int(i) => *i as f64,
        Value::Float(f) => *f,
        Value::Bool(b) => *b as i64 as f64,
        Value::Str(s) | Value::Safe(s) => s.trim().parse::<f64>().unwrap_or(0.0),
        _ => 0.0,
    }))
}

fn round(v: &Value, args: &[Value]) -> Result<Value, String> {
    let f = v.as_f64().ok_or_else(|| cannot("round", v))?;
    let precision = arg_int(args, 0, 0)?.clamp(0, 12) as i32;
    let method = arg_str(args, 1, "common");
    let factor = 10f64.powi(precision);
    let scaled = f * factor;
    let r = match method.as_str() {
        "common" => scaled.round(),
        "floor" => scaled.floor(),
        "ceil" => scaled.ceil(),
        other => return Err(format!("unknown rounding method '{}'", other)),
    };
    Ok(Value::Float(r / factor))
}

fn abs(v: &Value, _: &[Value]) -> Result<Value, String> {
    match v {
        Value::Int(i) => Ok(Value::Int(i.abs())),
        Value::Float(f) => Ok(Value::Float(f.abs())),
        other => Err(cannot("abs", other)),
    }
}

fn indent(v: &Value, args: &[Value]) -> Result<Value, String> {
    let s = text(v)?;
    let width = arg_int(args, 0, 4)?.max(0) as usize;
    let indent_first = arg_bool(args, 1);
    let pad = " ".repeat(width);
    let mut out = String::with_capacity(s.len());
    for (i, line) in s.split('\n').enumerate() {
        if i > 0 {
            out.push('\n');
        }
        if (i > 0 || indent_first) && !line.is_empty() {
            out.push_str(&pad);
        }
        out.push_str(line);
    }
    Ok(Value::Str(out))
}

fn center(v: &Value, args: &[Value]) -> Result<Value, String> {
    let s = text(v)?;
    let width = arg_int(args, 0, 80)?.max(0) as usize;
    let len = s.chars().count();
    if len >= width {
        return Ok(Value::Str(s));
    }
    let total = width - len;
    let left = total / 2;
    Ok(Value::Str(format!("{}{}{}", " ".repeat(left), s, " ".repeat(total - left))))
}

fn split(v: &Value, args: &[Value]) -> Result<Value, String> {
    let s = text(v)?;
    let parts: Vec<Value> = match args.first() {
        None | Some(Value::Null) => s.split_whitespace().map(|p| Value::Str(p.to_string())).collect(),
        Some(sep) => {
            let sep = sep.render_string();
            if sep.is_empty() {
                return Err("empty separator".into());
            }
            s.split(sep.as_str()).map(|p| Value::Str(p.to_string())).collect()
        }
    };
    Ok(Value::List(parts))
}

fn batch(v: &Value, args: &[Value]) -> Result<Value, String> {
    let size = arg_int(args, 0, 1)?;
    if size <= 0 {
        return Err("batch size must be positive".into());
    }
    let items = seq(v, "batch")?;
    let fill = args.get(1).cloned();
    let mut out = Vec::new();
    for chunk in items.chunks(size as usize) {
        let mut c = chunk.to_vec();
        if let Some(f) = &fill {
            while c.len() < size as usize {
                c.push(f.clone());
            }
        }
        out.push(Value::List(c));
    }
    Ok(Value::List(out))
}

fn sum(v: &Value, args: &[Value]) -> Result<Value, String> {
    let attr = args.first().and_then(Value::as_str).map(str::to_string);
    let mut int_total: i64 = 0;
    let mut float_total: f64 = 0.0;
    let mut is_float = false;
    for item in seq(v, "sum")? {
        let x = sort_key(&item, attr.as_deref());
        match x {
            Value::Int(i) => int_total = int_total.checked_add(i).ok_or("integer overflow in sum")?,
            Value::Float(f) => {
                is_float = true;
                float_total += f;
            }
            Value::Null => {}
            other => return Err(format!("cannot sum a {}", other.type_name())),
        }
    }
    Ok(if is_float { Value::Float(float_total + int_total as f64) } else { Value::Int(int_total) })
}

fn min_max(v: &Value, args: &[Value], want: Ordering) -> Result<Value, String> {
    let attr = args.first().and_then(Value::as_str).map(str::to_string);
    let mut best: Option<Value> = None;
    for item in seq(v, if want == Ordering::Less { "min" } else { "max" })? {
        best = Some(match best {
            None => item,
            Some(b) => {
                let ord = sort_key(&item, attr.as_deref())
                    .compare(&sort_key(&b, attr.as_deref()))
                    .ok_or("values are not comparable")?;
                if ord == want {
                    item
                } else {
                    b
                }
            }
        });
    }
    Ok(best.unwrap_or_default())
}

fn items(v: &Value, _: &[Value]) -> Result<Value, String> {
    let m = map_of(v)?;
    Ok(Value::List(m.iter().map(|(k, val)| Value::List(vec![Value::Str(k.clone()), val.clone()])).collect()))
}

fn map_attr(v: &Value, args: &[Value]) -> Result<Value, String> {
    let attr = args.first().and_then(Value::as_str).ok_or("'map' needs an attribute name")?;
    let items = seq(v, "map")?;
    Ok(Value::List(items.iter().map(|i| sort_key(i, Some(attr))).collect()))
}

fn select_attr(v: &Value, args: &[Value], keep: bool) -> Result<Value, String> {
    let attr = args.first().and_then(Value::as_str).ok_or("an attribute name is required")?;
    let items = seq(v, if keep { "selectattr" } else { "rejectattr" })?;
    let want = args.get(1);
    Ok(Value::List(
        items
            .into_iter()
            .filter(|i| {
                let a = sort_key(i, Some(attr));
                let hit = match want {
                    Some(w) => a.loose_eq(w),
                    None => a.is_truthy(),
                };
                hit == keep
            })
            .collect(),
    ))
}

fn filesize(v: &Value, args: &[Value]) -> Result<Value, String> {
    let bytes = v.as_f64().ok_or_else(|| cannot("filesizeformat", v))?;
    let binary = arg_bool(args, 0);
    let (base, units): (f64, [&str; 5]) = if binary {
        (1024.0, ["Bytes", "KiB", "MiB", "GiB", "TiB"])
    } else {
        (1000.0, ["Bytes", "kB", "MB", "GB", "TB"])
    };
    if bytes < base {
        let n = bytes as i64;
        return Ok(Value::Str(if n == 1 { "1 Byte".to_string() } else { format!("{} Bytes", n) }));
    }
    let mut size = bytes;
    let mut unit = 0;
    while size >= base && unit < units.len() - 1 {
        size /= base;
        unit += 1;
    }
    Ok(Value::Str(format!("{:.1} {}", size, units[unit])))
}
