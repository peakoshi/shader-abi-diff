#![forbid(unsafe_code)]

use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    time::{SystemTime, UNIX_EPOCH},
};

#[path = "../examples/support/mod.rs"]
mod support;
use support::{Words, shifted_uniform};

const CLI: &str = env!("CARGO_BIN_EXE_shader-abi-diff");

struct Fixtures {
    root: PathBuf,
    files: Vec<PathBuf>,
}

impl Fixtures {
    fn new() -> Self {
        let serial = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let name = format!("shader abi test {}-{serial}", std::process::id());
        let root = Path::new(CLI).parent().unwrap().join(name);
        fs::create_dir(&root).unwrap();
        Self {
            root,
            files: Vec::new(),
        }
    }

    fn write(&mut self, name: &str, words: &[u32]) -> PathBuf {
        let file = self.root.join(name);
        self.files.push(file.clone());
        let bytes = words
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect::<Vec<_>>();
        fs::write(&file, bytes).unwrap();
        file
    }

    fn run(&self, args: &[&str]) -> Output {
        Command::new(CLI)
            .current_dir(&self.root)
            .args(args)
            .output()
            .unwrap()
    }
}

impl Drop for Fixtures {
    fn drop(&mut self) {
        for file in &self.files {
            let _ = fs::remove_file(file);
        }
        let _ = fs::remove_dir(&self.root);
    }
}

#[test]
fn cli_snapshot_and_diff_exit_statuses() {
    let mut f = Fixtures::new();
    f.write("old file.spv", &shifted_uniform(16, 2, 0));
    f.write("equal.spv", &shifted_uniform(16, 2, 100));
    f.write("changed.spv", &shifted_uniform(20, 2, 0));
    f.write("moved.spv", &shifted_uniform(16, 3, 0));
    f.write("empty.spv", &Words::new(0x0001_0000).0);

    let snapshot = f.run(&[
        "snapshot",
        "old file.spv",
        "--entry",
        "main",
        "--stage",
        "5",
    ]);
    assert_eq!(snapshot.status.code(), Some(0));
    let stdout = String::from_utf8(snapshot.stdout).unwrap();
    assert!(stdout.starts_with("shader-abi-diff v1\nentry compute \"main\"\n"));
    assert!(stdout.contains("descriptor set 0 binding 2 = uniform-buffer"));

    let equal = f.run(&["diff", "old file.spv", "equal.spv"]);
    assert_eq!(equal.status.code(), Some(0));
    assert_eq!(equal.stdout, b"No ABI changes.\n");

    let breaking = f.run(&["diff", "old file.spv", "changed.spv"]);
    assert_eq!(breaking.status.code(), Some(1));
    assert!(breaking.stderr.is_empty());
    assert_eq!(
        breaking.stdout,
        b"breaking: entry compute \"main\" / descriptor set 0 binding 2 / block / member[1] / offset: 16 -> 20\n"
    );

    let moved = f.run(&["diff", "old file.spv", "moved.spv"]);
    assert_eq!(moved.status.code(), Some(1));
    assert_eq!(
        moved.stdout,
        b"breaking: entry compute \"main\" / descriptor set 0 binding 2 removed (uniform-buffer)\nbreaking: entry compute \"main\" / descriptor set 0 binding 3 added (uniform-buffer)\n"
    );

    let added = f.run(&[
        "diff",
        "empty.spv",
        "old file.spv",
        "--entry",
        "main",
        "--stage",
        "compute",
    ]);
    assert_eq!(added.status.code(), Some(0));
    assert_eq!(added.stdout, b"compatible: entry compute \"main\" added\n");
    let removed = f.run(&[
        "diff",
        "old file.spv",
        "empty.spv",
        "--entry",
        "main",
        "--stage",
        "compute",
    ]);
    assert_eq!(removed.status.code(), Some(1));
    assert_eq!(
        removed.stdout,
        b"breaking: entry compute \"main\" removed\n"
    );
}

#[test]
fn cli_malformed_missing_and_invalid_selection_return_status_two() {
    let mut f = Fixtures::new();
    f.write("bad.spv", &[0]);
    let option_like = f.write("-shader.spv", &shifted_uniform(16, 2, 0));
    assert!(option_like.exists());
    let cases: &[(&[&str], &str)] = &[
        (&["snapshot", "bad.spv"], "bad.spv: SPIR-V header"),
        (&["snapshot", "missing.spv"], "missing.spv:"),
        (&["diff", "-shader.spv"], "unexpected or repeated option"),
        (
            &["snapshot", "-shader.spv", "--entry", "main"],
            "unexpected or repeated option",
        ),
        (
            &["snapshot", "--stage", "compute", "--", "-shader.spv"],
            "must be used together",
        ),
        (
            &[
                "snapshot",
                "--entry",
                "main",
                "--stage",
                "vertex",
                "--",
                "-shader.spv",
            ],
            "no entry matches",
        ),
        (
            &[
                "diff",
                "--entry",
                "missing",
                "--stage",
                "compute",
                "--",
                "-shader.spv",
                "-shader.spv",
            ],
            "no entry matches",
        ),
    ];
    for (args, message) in cases {
        let output = f.run(args);
        assert_eq!(output.status.code(), Some(2), "{args:?}");
        assert!(output.stdout.is_empty());
        assert!(
            String::from_utf8(output.stderr).unwrap().contains(message),
            "{args:?}"
        );
    }
    assert_eq!(
        f.run(&["snapshot", "--", "-shader.spv"]).status.code(),
        Some(0)
    );
    assert_eq!(f.run(&["--help"]).status.code(), Some(0));
}
