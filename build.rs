fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        println!("cargo:rerun-if-changed=assets/etch.ico");
        let mut res = winresource::WindowsResource::new();
        res.set_icon("assets/etch.ico");
        res.set("ProductName", "Etch");
        res.set("FileDescription", "Etch — Infinite-Canvas Study & Mindmapping");
        res.compile().expect("failed to compile Windows resources");
    }
}
