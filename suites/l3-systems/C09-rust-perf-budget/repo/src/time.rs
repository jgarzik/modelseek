//! Timestamp handling.
//!
//! All timestamps inside loglens are UTC milliseconds since the Unix epoch.
//! Input timestamps use a subset of RFC 3339:
//!
//! ```text
//! YYYY-MM-DDTHH:MM:SS[.fraction](Z|+HH:MM|-HH:MM)
//! ```
//!
//! The fraction may have 1 to 9 digits; anything below millisecond precision
//! is truncated (not rounded). `t` and `z` are accepted in lower case.

/// UTC milliseconds since 1970-01-01T00:00:00Z.
pub type Millis = i64;

const MS_PER_SEC: i64 = 1_000;
const MS_PER_DAY: i64 = 86_400_000;

/// Number of days from 1970-01-01 to the given proleptic Gregorian date.
pub fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    // Shift the year so that it starts in March; February (and its leap day)
    // then sits at the end of the "computational" year.
    let y = if month <= 2 { year - 1 } else { year };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400; // [0, 399]
    let m = month as i64;
    let mp = if m > 2 { m - 3 } else { m + 9 }; // [0, 11]
    let doy = (153 * mp + 2) / 5 + day as i64 - 1; // [0, 365]
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy; // [0, 146096]
    era * 146_097 + doe - 719_468
}

/// Inverse of [`days_from_civil`]: returns `(year, month, day)`.
pub fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

fn is_leap(year: i64) -> bool {
    (year % 4 == 0 && year % 100 != 0) || year % 400 == 0
}

fn days_in_month(year: i64, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if is_leap(year) => 29,
        2 => 28,
        _ => 0,
    }
}

fn digits(b: &[u8], at: usize, n: usize) -> Result<u32, String> {
    if at + n > b.len() {
        return Err("timestamp too short".to_string());
    }
    let mut v = 0u32;
    for &c in &b[at..at + n] {
        if !c.is_ascii_digit() {
            return Err(format!("expected digit, found {:?}", c as char));
        }
        v = v * 10 + (c - b'0') as u32;
    }
    Ok(v)
}

fn expect(b: &[u8], at: usize, want: &[u8]) -> Result<(), String> {
    match b.get(at) {
        Some(c) if want.contains(c) => Ok(()),
        Some(c) => Err(format!("unexpected {:?} at offset {}", *c as char, at)),
        None => Err("timestamp too short".to_string()),
    }
}

/// Parses an RFC 3339 timestamp into UTC milliseconds.
pub fn parse_rfc3339(s: &str) -> Result<Millis, String> {
    let b = s.as_bytes();
    let year = digits(b, 0, 4)? as i64;
    expect(b, 4, b"-")?;
    let month = digits(b, 5, 2)?;
    expect(b, 7, b"-")?;
    let day = digits(b, 8, 2)?;
    expect(b, 10, b"Tt")?;
    let hour = digits(b, 11, 2)?;
    expect(b, 13, b":")?;
    let minute = digits(b, 14, 2)?;
    expect(b, 16, b":")?;
    let second = digits(b, 17, 2)?;

    if !(1..=12).contains(&month) {
        return Err(format!("month out of range: {month}"));
    }
    if day == 0 || day > days_in_month(year, month) {
        return Err(format!("day out of range: {day}"));
    }
    if hour > 23 || minute > 59 || second > 59 {
        return Err("time of day out of range".to_string());
    }

    let mut pos = 19;
    let mut millis = 0i64;
    if b.get(pos) == Some(&b'.') {
        pos += 1;
        let start = pos;
        while pos < b.len() && b[pos].is_ascii_digit() {
            pos += 1;
        }
        let frac = &b[start..pos];
        if frac.is_empty() || frac.len() > 9 {
            return Err("bad fractional seconds".to_string());
        }
        for i in 0..3 {
            millis *= 10;
            if let Some(&c) = frac.get(i) {
                millis += (c - b'0') as i64;
            }
        }
    }

    let offset_ms: i64 = match b.get(pos) {
        Some(b'Z') | Some(b'z') => {
            pos += 1;
            0
        }
        Some(&sign @ (b'+' | b'-')) => {
            let oh = digits(b, pos + 1, 2)? as i64;
            expect(b, pos + 3, b":")?;
            let om = digits(b, pos + 4, 2)? as i64;
            if oh > 23 || om > 59 {
                return Err("offset out of range".to_string());
            }
            pos += 6;
            let off = (oh * 60 + om) * 60 * MS_PER_SEC;
            if sign == b'+' {
                off
            } else {
                -off
            }
        }
        Some(c) => return Err(format!("unexpected {:?} in timestamp", *c as char)),
        None => return Err("missing UTC offset".to_string()),
    };
    if pos != b.len() {
        return Err("trailing characters after timestamp".to_string());
    }

    let days = days_from_civil(year, month, day);
    let secs = hour as i64 * 3600 + minute as i64 * 60 + second as i64;
    Ok(days * MS_PER_DAY + secs * MS_PER_SEC + millis - offset_ms)
}

/// Formats UTC milliseconds as `YYYY-MM-DDTHH:MM:SS.mmmZ`.
pub fn format_millis(ms: Millis) -> String {
    let days = ms.div_euclid(MS_PER_DAY);
    let rem = ms.rem_euclid(MS_PER_DAY);
    let (y, m, d) = civil_from_days(days);
    let secs = rem / MS_PER_SEC;
    let frac = rem % MS_PER_SEC;
    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}.{:03}Z",
        y,
        m,
        d,
        secs / 3600,
        (secs / 60) % 60,
        secs % 60,
        frac
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn epoch_round_trip() {
        assert_eq!(parse_rfc3339("1970-01-01T00:00:00Z").unwrap(), 0);
        assert_eq!(format_millis(0), "1970-01-01T00:00:00.000Z");
    }

    #[test]
    fn civil_round_trip_over_range() {
        for days in (-800_000..800_000).step_by(997) {
            let (y, m, d) = civil_from_days(days);
            assert_eq!(days_from_civil(y, m, d), days);
        }
    }

    #[test]
    fn offsets_and_fractions() {
        let a = parse_rfc3339("2024-02-29T23:30:00.123456+01:30").unwrap();
        let b = parse_rfc3339("2024-02-29T22:00:00.123Z").unwrap();
        assert_eq!(a, b);
        assert_eq!(format_millis(a), "2024-02-29T22:00:00.123Z");
        assert_eq!(
            parse_rfc3339("2024-03-01t00:00:00.9z").unwrap(),
            parse_rfc3339("2024-03-01T00:00:00.900Z").unwrap()
        );
    }

    #[test]
    fn rejects_garbage() {
        for bad in [
            "",
            "2024-02-30T00:00:00Z",
            "2023-02-29T00:00:00Z",
            "2024-13-01T00:00:00Z",
            "2024-01-01 00:00:00Z",
            "2024-01-01T24:00:00Z",
            "2024-01-01T00:00:00",
            "2024-01-01T00:00:00.Z",
            "2024-01-01T00:00:00Zx",
            "2024-01-01T00:00:00+0100",
        ] {
            assert!(parse_rfc3339(bad).is_err(), "accepted {bad:?}");
        }
    }
}
