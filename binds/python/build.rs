//! macOS: the `gpu` feature pulls `buildid` (via CubeCL), which references
//! `__mh_execute_header`, a symbol only executables define. Let the extension module
//! resolve it at load time from the host executable (`python`) instead of failing to link.
fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        println!("cargo:rustc-cdylib-link-arg=-Wl,-U,__mh_execute_header");
    }
}
