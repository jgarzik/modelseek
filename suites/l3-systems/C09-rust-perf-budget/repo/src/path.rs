//! Request path normalization.
//!
//! Paths are grouped by "route" so that `/api/items/42` and `/api/items/97`
//! count as the same endpoint. Rules, applied in order:
//!
//! 1. `-` (no path) is kept as is.
//! 2. Everything from the first `?` or `#` is dropped.
//! 3. Empty segments are dropped (`//a///b/` becomes `/a/b`).
//! 4. Each segment is replaced by a placeholder if it looks like an id:
//!    * all ASCII digits                              -> `:id`
//!    * a UUID (8-4-4-4-12 hex digits, any case)      -> `:uuid`
//!    * 8+ hex digits containing a digit AND a letter -> `:hex`
//! 5. The result always starts with `/`; the root is `/`.

fn is_hex(c: u8) -> bool {
    c.is_ascii_hexdigit()
}

fn is_uuid(seg: &[u8]) -> bool {
    if seg.len() != 36 {
        return false;
    }
    seg.iter().enumerate().all(|(i, &c)| match i {
        8 | 13 | 18 | 23 => c == b'-',
        _ => is_hex(c),
    })
}

fn is_hex_id(seg: &[u8]) -> bool {
    seg.len() >= 8
        && seg.iter().all(|&c| is_hex(c))
        && seg.iter().any(|c| c.is_ascii_digit())
        && seg.iter().any(|c| c.is_ascii_alphabetic())
}

/// Classifies a single path segment.
pub fn normalize_segment(seg: &str) -> &str {
    let b = seg.as_bytes();
    if !b.is_empty() && b.iter().all(|c| c.is_ascii_digit()) {
        ":id"
    } else if is_uuid(b) {
        ":uuid"
    } else if is_hex_id(b) {
        ":hex"
    } else {
        seg
    }
}

/// Normalizes a raw request path into its route.
pub fn normalize(raw: &str) -> String {
    if raw == "-" {
        return "-".to_string();
    }
    let end = raw.find(['?', '#']).unwrap_or(raw.len());
    let mut out = String::with_capacity(end + 1);
    for seg in raw[..end].split('/').filter(|s| !s.is_empty()) {
        out.push('/');
        out.push_str(normalize_segment(seg));
    }
    if out.is_empty() {
        out.push('/');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::normalize;

    #[test]
    fn placeholders() {
        assert_eq!(normalize("/api/items/42"), "/api/items/:id");
        assert_eq!(
            normalize("/u/0f8fad5b-d9cb-469f-a165-70867728950e/x"),
            "/u/:uuid/x"
        );
        assert_eq!(normalize("/blob/deadbeef01"), "/blob/:hex");
        assert_eq!(normalize("/blob/deadbeef"), "/blob/deadbeef");
        assert_eq!(normalize("/blob/12345678"), "/blob/:id");
        assert_eq!(normalize("/v2/abc"), "/v2/abc");
    }

    #[test]
    fn structure() {
        assert_eq!(normalize("-"), "-");
        assert_eq!(normalize(""), "/");
        assert_eq!(normalize("/"), "/");
        assert_eq!(normalize("//a///b/"), "/a/b");
        assert_eq!(normalize("a/b"), "/a/b");
        assert_eq!(normalize("/search?q=1/2"), "/search");
        assert_eq!(normalize("/doc#7"), "/doc");
    }
}
