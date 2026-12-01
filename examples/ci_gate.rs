#![forbid(unsafe_code)]

mod support;

use shader_abi_diff::{Module, Severity, diff};
use support::shifted_uniform;

fn main() -> Result<(), shader_abi_diff::Error> {
    let old = Module::from_words(&shifted_uniform(16, 2, 0))?.snapshot()?;
    let new = Module::from_words(&shifted_uniform(20, 2, 0))?.snapshot()?;
    let changes = diff(&old, &new);

    assert_eq!(changes.len(), 1);
    assert_eq!(changes[0].severity, Severity::Breaking);
    println!("{}", changes[0]);
    Ok(())
}
