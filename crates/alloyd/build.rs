fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        let source = "../../native/macos/daemon_owner.m";
        println!("cargo:rerun-if-changed={source}");
        cc::Build::new()
            .file(source)
            .flag("-fblocks")
            .flag("-fobjc-arc")
            .compile("alloy_macos");
        println!("cargo:rustc-link-lib=framework=Foundation");
    }
}
