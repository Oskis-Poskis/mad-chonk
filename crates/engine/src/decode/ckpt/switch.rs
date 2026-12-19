//! ckpt switch (HS2): the trunk's `fd3f120` declared this test module but never committed the file,
//! leaving `cargo test -p engine` broken (lib test build). The master lineage carries the benchmark
//! (`12b4a82:crates/engine/src/decode/ckpt/switch.rs`) against a different checkpoint API; this stub
//! restores the module so the lib tests build. Port the master benchmark when the APIs meet again.
