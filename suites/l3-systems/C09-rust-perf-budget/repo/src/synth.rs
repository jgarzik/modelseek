//! Deterministic synthetic log generator, used for benchmarks and tests.
//!
//! The output depends only on the [`SynthSpec`]; the same spec always yields
//! byte-identical files.

/// Parameters of a synthetic data set.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SynthSpec {
    /// Total number of lines over all files.
    pub lines: usize,
    /// Number of distinct users.
    pub users: usize,
    /// Number of input files the lines are spread over.
    pub files: usize,
    pub seed: u64,
}

impl Default for SynthSpec {
    fn default() -> Self {
        SynthSpec {
            lines: 10_000,
            users: 1_000,
            files: 2,
            seed: 1,
        }
    }
}

/// xorshift64* generator.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

const ROUTES: [&str; 12] = [
    "/",
    "/login",
    "/logout",
    "/api/v1/items/{n}",
    "/api/v1/items/{n}/reviews",
    "/api/v1/cart",
    "/api/v1/cart/{n}",
    "/api/v1/search?q={n}",
    "/static/{h}.js",
    "/u/{u}/settings",
    "/api/v1/orders/{n}",
    "/health",
];

const METHODS: [&str; 4] = ["GET", "GET", "POST", "DELETE"];
const MESSAGES: [&str; 5] = [
    "ok",
    "cache miss",
    "slow upstream",
    "retrying \\\"db\\\"",
    "done",
];

/// 2024-03-05T00:00:00Z
const START_MS: i64 = 1_709_596_800_000;

fn fmt_ts(ms: i64) -> String {
    // Self-contained so the generator has no dependency on the parser.
    let days = ms.div_euclid(86_400_000);
    let rem = ms.rem_euclid(86_400_000);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + if m <= 2 { 1 } else { 0 };
    let s = rem / 1000;
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}.{:03}Z",
        s / 3600,
        (s / 60) % 60,
        s % 60,
        rem % 1000
    )
}

fn route(rng: &mut Rng, user: usize) -> String {
    let tpl = ROUTES[rng.below(ROUTES.len() as u64) as usize];
    tpl.replace("{n}", &rng.below(5000).to_string())
        .replace("{h}", &format!("{:010x}", rng.next() >> 24 | 1 << 36))
        .replace("{u}", &user.to_string())
}

/// Generates the data set as `(file name, contents)` pairs.
pub fn generate(spec: &SynthSpec) -> Vec<(String, String)> {
    let mut rng = Rng::new(spec.seed);
    let files = spec.files.max(1);
    let users = spec.users.max(1);
    let mut out: Vec<String> = vec![String::new(); files];
    // Average spacing so the data set covers roughly two hours.
    let step = (2 * 3_600_000 / spec.lines.max(1) as i64).max(1);
    let mut clock = START_MS;
    // A small pool of "currently active" users makes sessions longer than
    // a single request.
    let mut active: Vec<usize> = (0..users.min(64)).collect();
    let mut req_no = 0u64;
    let mut written = 0usize;

    while written < spec.lines {
        clock += rng.below(2 * step as u64 + 1) as i64;
        let f = rng.below(files as u64) as usize;
        let roll = rng.below(1000);
        if roll < 2 {
            out[f].push_str("garbage line without timestamp\n");
            written += 1;
            continue;
        }
        if roll < 4 {
            out[f].push_str("# rotated\n");
            written += 1;
            continue;
        }
        let user = if rng.below(100) < 55 {
            active[rng.below(active.len() as u64) as usize]
        } else {
            let u = rng.below(users as u64) as usize;
            let slot = rng.below(active.len() as u64) as usize;
            active[slot] = u;
            u
        };
        let status = match rng.below(100) {
            0..=1 => 503,
            2..=4 => 404,
            5 => 500,
            _ => 200,
        };
        let level = match (status, rng.below(50)) {
            (500.., _) => "ERROR",
            (404, _) => "WARN",
            (_, 0) => "DEBUG",
            (_, 1) => "warn",
            _ => "INFO",
        };
        req_no += 1;
        let line = format!(
            "{} host=web-{:02} user=user-{:07} req=r{:x} level={} method={} path={} status={} dur_ms={} bytes={} msg=\"{}\"\n",
            fmt_ts(clock),
            rng.below(6),
            user,
            req_no,
            level,
            METHODS[rng.below(METHODS.len() as u64) as usize],
            route(&mut rng, user),
            status,
            rng.below(400) + rng.below(400) * (status / 500) as u64,
            rng.below(40_000),
            MESSAGES[rng.below(MESSAGES.len() as u64) as usize],
        );
        out[f].push_str(&line);
        written += 1;
        // Occasionally the edge proxy logs the same request too.
        if written < spec.lines && rng.below(100) < 3 {
            let g = (f + 1) % files;
            let dup_ts = clock + rng.below(3) as i64;
            out[g].push_str(&format!(
                "{} host=edge user=user-{:07} req=r{:x} level=INFO path=/edge status={}\n",
                fmt_ts(dup_ts),
                user,
                req_no,
                status
            ));
            written += 1;
        }
    }

    out.into_iter()
        .enumerate()
        .map(|(i, text)| (format!("part-{i}.log"), text))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_and_sized() {
        let spec = SynthSpec {
            lines: 500,
            users: 40,
            files: 3,
            seed: 9,
        };
        let a = generate(&spec);
        assert_eq!(a, generate(&spec));
        let total: usize = a.iter().map(|(_, t)| t.lines().count()).sum();
        assert_eq!(total, 500);
    }

    #[test]
    fn timestamp_format() {
        assert_eq!(fmt_ts(START_MS), "2024-03-05T00:00:00.000Z");
        assert_eq!(
            crate::time::format_millis(START_MS + 86_399_999),
            fmt_ts(START_MS + 86_399_999)
        );
    }
}
