// Temporary controlled failure for runner-isolation admission/merge protection.
// This probe branch must never merge.
#[test]
fn controlled_runner_isolation_native_failure() {
    panic!("Intentional native assertion failure: verify required isolated macOS check and aggregates block merging");
}
