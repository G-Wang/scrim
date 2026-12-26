// Cargo target runner for `cargo xtask wasm-check`. No host clock or other imports.
const bytes = require('node:fs').readFileSync(process.argv[2]);
const { main } = new WebAssembly.Instance(new WebAssembly.Module(bytes), {}).exports;
require('node:assert/strict').equal(main(0, 0), 0);
