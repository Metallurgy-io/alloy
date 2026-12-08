# Rust protocol tests

Protocol expectations are embedded directly in `tests/protocol.rs`.
Run `cargo test -p inkling --test protocol` without Python or generation steps.

The embedded cases retain their historical renderer/tokenizer provenance as data.
They are assertions exercised by the Rust implementation, not a running upstream
oracle. Model numerical fidelity and production qualification remain separate gates.

Historical Python generators and diagnostics are archived outside the checkout;
they are not part of the maintained Rust test workflow.
