//! A program runs its own `fn main` on its own, or one it imports by name, and
//! not the `main` of a module it merely imports from.

use std::process::Command;

fn run(entry: &str) -> String {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("lib.nsl"),
        "fn helper() -> int:\n    return 7\n\nfn main():\n    print(\"lib main\")\n",
    )
    .expect("write lib.nsl");
    let path = dir.path().join("entry.nsl");
    std::fs::write(&path, entry).expect("write entry.nsl");
    let out = Command::new(env!("CARGO_BIN_EXE_nsl"))
        .arg("run")
        .arg(&path)
        .output()
        .expect("run nsl");
    assert!(
        out.status.success(),
        "nsl run failed: {}\nsource:\n{entry}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).replace("\r\n", "\n")
}

#[test]
fn a_program_of_definitions_does_not_run_an_imported_main() {
    assert_eq!(run("from lib import helper\n\nfn f() -> int:\n    return helper()\n"), "");
    assert_eq!(run("from lib import helper\n"), "");
    assert_eq!(run("from lib import *\n\nfn f() -> int:\n    return helper()\n"), "");
}

#[test]
fn its_own_main_still_runs() {
    let own = "from lib import helper\n\nfn main():\n    print(helper())\n";
    assert_eq!(run(own), "7\n");
}

#[test]
fn a_main_imported_by_name_still_runs() {
    assert_eq!(run("from lib import main\n"), "lib main\n");
}

#[test]
fn statements_run_without_the_imported_main() {
    assert_eq!(run("from lib import helper\n\nprint(helper())\n"), "7\n");
}
