// Temporary runner-isolation failure control. Never merge this branch.
#[test]
fn controlled_runner_isolation_native_failure() {
    panic!("Intentional runner-isolation native failure");
}
