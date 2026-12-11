use loglens::config::{parse_args, Command, USAGE};
use loglens::{run_report, synth, Error, Input};
use std::io::Write;
use std::path::Path;
use std::process::ExitCode;

fn run(args: &[String]) -> Result<(), Error> {
    match parse_args(args)? {
        Command::Help => {
            print!("{USAGE}");
            Ok(())
        }
        Command::Report { config, files } => {
            let mut texts = Vec::with_capacity(files.len());
            for f in &files {
                let text =
                    std::fs::read_to_string(f).map_err(|e| Error::Io(format!("{f}: {e}")))?;
                texts.push(text);
            }
            let inputs: Vec<Input<'_>> = files
                .iter()
                .zip(&texts)
                .map(|(name, text)| Input { name, text })
                .collect();
            let report = run_report(&inputs, &config)?;
            let stdout = std::io::stdout();
            let mut lock = stdout.lock();
            lock.write_all(report.as_bytes())
                .map_err(|e| Error::Io(format!("stdout: {e}")))?;
            Ok(())
        }
        Command::Gen { spec, out_dir } => {
            std::fs::create_dir_all(&out_dir).map_err(|e| Error::Io(format!("{out_dir}: {e}")))?;
            for (name, text) in synth::generate(&spec) {
                let path = Path::new(&out_dir).join(&name);
                std::fs::write(&path, text)
                    .map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
                println!("{}", path.display());
            }
            Ok(())
        }
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("loglens: {e}");
            if matches!(e, Error::Usage(_)) {
                eprint!("{USAGE}");
            }
            ExitCode::from(2)
        }
    }
}
