#![forbid(unsafe_code)]

use std::{
    env,
    ffi::{OsStr, OsString},
    fs::File,
    io::{self, Read, Write},
    path::{Path, PathBuf},
    process::ExitCode,
};

use shader_abi_diff::{AbiSnapshot, EntryPoint, MAX_MODULE_BYTES, Module, Severity, Stage, diff};

const USAGE: &str = "\
Usage:
  shader-abi-diff snapshot MODULE.spv [--entry NAME --stage STAGE]
  shader-abi-diff diff OLD.spv NEW.spv [--entry NAME --stage STAGE]

Stage is a name such as vertex, fragment or compute, or an execution model number.
Exit status: 0 success or compatible, 1 breaking change, 2 input or usage error.
";

fn main() -> ExitCode {
    match run(env::args_os().skip(1).collect(), &mut io::stdout().lock()) {
        Ok(status) => ExitCode::from(status),
        Err(message) => {
            eprintln!("shader-abi-diff: {message}");
            ExitCode::from(2)
        }
    }
}

fn run(args: Vec<OsString>, output: &mut impl Write) -> Result<u8, String> {
    let [command, rest @ ..] = args.as_slice() else {
        return Err(USAGE.into());
    };
    let status = match command.to_str() {
        Some("--help" | "-h" | "help") if rest.is_empty() => {
            output.write_all(USAGE.as_bytes()).map_err(output_error)?;
            0
        }
        Some("--version" | "-V") if rest.is_empty() => {
            writeln!(output, "shader-abi-diff {}", env!("CARGO_PKG_VERSION"))
                .map_err(output_error)?;
            0
        }
        Some("snapshot") => {
            let Args { paths, selection } = arguments(rest, 1)?;
            let snapshot = read_snapshot(&paths[0], selection.as_ref())?;
            require_selected(selection, snapshot.entries().is_empty())?;
            output
                .write_all(snapshot.canonical_text().as_bytes())
                .map_err(output_error)?;
            0
        }
        Some("diff") => {
            let Args { paths, selection } = arguments(rest, 2)?;
            let old = read_snapshot(&paths[0], selection.as_ref())?;
            let new = read_snapshot(&paths[1], selection.as_ref())?;
            require_selected(
                selection,
                old.entries().is_empty() && new.entries().is_empty(),
            )?;
            let changes = diff(&old, &new);
            if changes.is_empty() {
                writeln!(output, "No ABI changes.").map_err(output_error)?;
            }
            for change in &changes {
                writeln!(output, "{change}").map_err(output_error)?;
            }
            u8::from(
                changes
                    .iter()
                    .any(|change| change.severity == Severity::Breaking),
            )
        }
        _ => return Err(USAGE.into()),
    };
    output.flush().map_err(output_error)?;
    Ok(status)
}

fn require_selected(selection: Option<EntryPoint>, empty: bool) -> Result<(), String> {
    if let Some(entry) = selection.filter(|_| empty) {
        return Err(format!("no entry matches {entry}"));
    }
    Ok(())
}

struct Args {
    paths: Vec<PathBuf>,
    selection: Option<EntryPoint>,
}

fn arguments(rest: &[OsString], file_count: usize) -> Result<Args, String> {
    let mut stage = None;
    let mut name = None;
    let mut paths = Vec::with_capacity(file_count);
    let mut args = rest.iter();
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("--stage") if stage.is_none() => {
                stage = Some(
                    option_value(&mut args, "--stage")?
                        .parse::<Stage>()
                        .map_err(str::to_string)?,
                );
            }
            Some("--entry") if name.is_none() => {
                name = Some(option_value(&mut args, "--entry")?.to_owned());
            }
            Some("--") => {
                paths.extend(args.map(PathBuf::from));
                break;
            }
            _ if arg.as_encoded_bytes().starts_with(b"-") => {
                return Err(format!(
                    "unexpected or repeated option {}",
                    arg.to_string_lossy()
                ));
            }
            _ => paths.push(PathBuf::from(arg)),
        }
    }
    if paths.len() != file_count {
        return Err(USAGE.into());
    }
    let selection = match (name, stage) {
        (Some(name), Some(stage)) => Some(EntryPoint::new(stage, name)),
        (None, None) => None,
        _ => return Err("--entry and --stage must be used together".into()),
    };
    Ok(Args { paths, selection })
}

fn option_value<'a>(
    args: &mut impl Iterator<Item = &'a OsString>,
    option: &str,
) -> Result<&'a str, String> {
    args.next()
        .and_then(|value| OsStr::to_str(value.as_os_str()))
        .ok_or_else(|| format!("{option} requires a UTF-8 value"))
}

fn read_snapshot(path: &Path, selection: Option<&EntryPoint>) -> Result<AbiSnapshot, String> {
    let path_error = |error: &dyn std::fmt::Display| format!("{}: {error}", path.display());
    let file = File::open(path).map_err(|error| path_error(&error))?;
    let mut bytes = Vec::new();
    file.take(MAX_MODULE_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| path_error(&error))?;
    let module = Module::from_bytes(&bytes).map_err(|error| path_error(&error))?;
    let snapshot = match selection {
        Some(entry) => module.snapshot_entry(entry),
        None => module.snapshot(),
    };
    snapshot.map_err(|error| path_error(&error))
}

fn output_error(error: io::Error) -> String {
    format!("could not write output: {error}")
}
