//! Splitting template source into text and tag segments.
//!
//! The lexer recognises three tag forms:
//!
//! * `{{ expr }}`   — output
//! * `{% stmt %}`   — statement
//! * `{# note #}`   — comment (dropped)
//!
//! A `-` directly inside a delimiter (`{{-`, `-%}` …) strips whitespace
//! on that side of the tag.  `{% raw %} … {% endraw %}` emits its body as
//! literal text.  With `trim_blocks`, the first newline after a statement or
//! comment tag is removed.

use crate::error::{Error, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SegKind {
    Text,
    Var,
    Block,
    Comment,
}

/// One lexical segment of a template.
#[derive(Debug, Clone, PartialEq)]
pub struct Segment {
    pub kind: SegKind,
    /// Literal text for `Text`; the inner source of a tag otherwise.
    pub content: String,
    /// Byte offset in the template source where `content` starts.
    pub offset: usize,
    /// Strip whitespace before this tag.
    pub trim_left: bool,
    /// Strip whitespace after this tag.
    pub trim_right: bool,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct LexOptions {
    pub trim_blocks: bool,
}

/// Lex `src` into segments.  Errors carry the byte offset of the problem in
/// `Error::message`'s companion return value.
pub fn lex(src: &str, opts: &LexOptions) -> std::result::Result<Vec<Segment>, (Error, usize)> {
    let mut segs = Vec::new();
    let bytes = src.as_bytes();
    let mut pos = 0;
    let mut text_start = 0;

    while pos + 1 < bytes.len() {
        if bytes[pos] != b'{' {
            pos += 1;
            continue;
        }
        let kind = match bytes[pos + 1] {
            b'{' => SegKind::Var,
            b'%' => SegKind::Block,
            b'#' => SegKind::Comment,
            _ => {
                pos += 1;
                continue;
            }
        };
        if pos > text_start {
            segs.push(text_seg(&src[text_start..pos], text_start));
        }
        let tag_start = pos;
        let closer = match kind {
            SegKind::Var => "}}",
            SegKind::Block => "%}",
            _ => "#}",
        };
        let mut inner_start = pos + 2;
        let trim_left = bytes.get(inner_start) == Some(&b'-');
        if trim_left {
            inner_start += 1;
        }
        let close = find_closer(src, inner_start, closer, kind != SegKind::Comment)
            .ok_or_else(|| (Error::syntax(format!("unclosed tag; expected '{}'", closer)), tag_start))?;
        let mut inner_end = close;
        let trim_right = inner_end > inner_start && bytes[inner_end - 1] == b'-';
        if trim_right {
            inner_end -= 1;
        }
        let content = src[inner_start..inner_end].to_string();
        pos = close + 2;
        text_start = pos;

        if kind == SegKind::Block && content.trim() == "raw" {
            let (raw_end, end_tag) = find_endraw(src, pos)
                .ok_or_else(|| (Error::syntax("unclosed 'raw' block; expected '{% endraw %}'"), tag_start))?;
            let mut body = src[pos..raw_end].to_string();
            if trim_right {
                body = body.trim_start().to_string();
            }
            if end_tag.trim_left {
                body = body.trim_end().to_string();
            }
            // The raw tag itself behaves like any other statement for
            // whitespace control on its outer sides.
            segs.push(Segment {
                kind: SegKind::Comment,
                content: String::new(),
                offset: inner_start,
                trim_left,
                trim_right: false,
            });
            segs.push(Segment { kind: SegKind::Text, content: body, offset: pos, trim_left: false, trim_right: false });
            segs.push(Segment {
                kind: SegKind::Comment,
                content: String::new(),
                offset: raw_end,
                trim_left: false,
                trim_right: end_tag.trim_right,
            });
            pos = end_tag.end;
            text_start = pos;
            continue;
        }

        segs.push(Segment { kind, content, offset: inner_start, trim_left, trim_right });
    }
    if text_start < src.len() {
        segs.push(text_seg(&src[text_start..], text_start));
    }
    apply_whitespace_control(&mut segs, opts);
    Ok(segs)
}

fn text_seg(s: &str, offset: usize) -> Segment {
    Segment { kind: SegKind::Text, content: s.to_string(), offset, trim_left: false, trim_right: false }
}

/// Find `closer` starting at `from`, skipping over quoted string literals
/// when `skip_strings` is set (so `{{ "}}" }}` works).
fn find_closer(src: &str, from: usize, closer: &str, skip_strings: bool) -> Option<usize> {
    let bytes = src.as_bytes();
    let cb = closer.as_bytes();
    let mut i = from;
    let mut quote: Option<u8> = None;
    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = quote {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == q {
                quote = None;
            }
            i += 1;
            continue;
        }
        if skip_strings && (b == b'"' || b == b'\'') {
            quote = Some(b);
            i += 1;
            continue;
        }
        if b == cb[0] && bytes.get(i + 1) == Some(&cb[1]) {
            return Some(i);
        }
        i += 1;
    }
    None
}

struct EndTag {
    end: usize,
    trim_left: bool,
    trim_right: bool,
}

/// Locate the `{% endraw %}` closing a raw block.  Returns the offset where
/// the raw body ends and information about the end tag.
fn find_endraw(src: &str, from: usize) -> Option<(usize, EndTag)> {
    let mut search = from;
    while let Some(rel) = src[search..].find("{%") {
        let start = search + rel;
        let mut i = start + 2;
        let trim_left = src[i..].starts_with('-');
        if trim_left {
            i += 1;
        }
        if let Some(close_rel) = src[i..].find("%}") {
            let close = i + close_rel;
            let mut inner = &src[i..close];
            let trim_right = inner.ends_with('-');
            if trim_right {
                inner = &inner[..inner.len() - 1];
            }
            if inner.trim() == "endraw" {
                return Some((start, EndTag { end: close + 2, trim_left, trim_right }));
            }
        }
        search = start + 2;
    }
    None
}

fn apply_whitespace_control(segs: &mut [Segment], opts: &LexOptions) {
    for i in 0..segs.len() {
        if segs[i].kind == SegKind::Text {
            continue;
        }
        if segs[i].trim_left && i > 0 && segs[i - 1].kind == SegKind::Text {
            let t = segs[i - 1].content.trim_end().to_string();
            segs[i - 1].content = t;
        }
        let strip_newline = opts.trim_blocks && matches!(segs[i].kind, SegKind::Block | SegKind::Comment);
        let trim_right = segs[i].trim_right;
        if i + 1 < segs.len() && segs[i + 1].kind == SegKind::Text {
            let next = &mut segs[i + 1];
            if trim_right {
                let trimmed = next.content.trim_start();
                next.offset += next.content.len() - trimmed.len();
                next.content = trimmed.to_string();
            } else if strip_newline {
                let cut = if next.content.starts_with("\r\n") {
                    2
                } else if next.content.starts_with('\n') {
                    1
                } else {
                    0
                };
                next.content.drain(..cut);
                next.offset += cut;
            }
        }
    }
}

/// Convenience wrapper used by tests and tools: lex and report errors with
/// the offset folded into the message.
pub fn lex_simple(src: &str) -> Result<Vec<Segment>> {
    lex(src, &LexOptions::default()).map_err(|(e, off)| Error::syntax(format!("{} at byte {}", e.message, off)))
}
