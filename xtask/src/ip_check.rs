use std::fmt;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

/// Maximum prefix bytes inspected when probing unknown extensions for binary NULs.
const BINARY_PROBE_BYTES: usize = 8 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Category {
    GodotCompat,
    RestrictedMarker,
    BinaryBypass,
    SymlinkForbidden,
    ExternalDenylist,
}

impl fmt::Display for Category {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Category::GodotCompat => f.write_str("godot-compat"),
            Category::RestrictedMarker => f.write_str("restricted-marker"),
            Category::BinaryBypass => f.write_str("binary-bypass"),
            Category::SymlinkForbidden => f.write_str("symlink-forbidden"),
            Category::ExternalDenylist => f.write_str("external-denylist"),
        }
    }
}

struct BuiltinRule {
    category: Category,
    /// Split into fragments and assembled at runtime so this source file can be
    /// scanned by the exact same rule set with zero file exclusions.
    parts: &'static [&'static str],
    case_sensitive: bool,
    word_boundary: bool,
    reason: &'static str,
}

#[derive(Debug, Clone)]
struct CompiledRule {
    category: Category,
    needle: String,
    needle_lower: String,
    case_sensitive: bool,
    word_boundary: bool,
    reason: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Violation {
    pub path: String,
    /// 0 indicates a path-level or file-level violation (not tied to a text line).
    pub line: usize,
    pub col: usize,
    pub category: Category,
    pub matched: String,
    pub reason: String,
}

impl fmt::Display for Violation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.line == 0 {
            write!(
                f,
                "{} [{}] `{}` ({})",
                self.path, self.category, self.matched, self.reason
            )
        } else {
            write!(
                f,
                "{}:{}:{} [{}] matched `{}` ({})",
                self.path, self.line, self.col, self.category, self.matched, self.reason
            )
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScanReport {
    pub files_scanned: usize,
    pub binary_files_skipped: usize,
    pub violations: Vec<Violation>,
}

/// Strictly generic, public-safe clean-room rules.
///
/// Private/local migration rules must NEVER be committed here; pass them via
/// `--denylist <path>` or `SCRIM_IP_DENYLIST` (gitignored locally as `/.scrim-denylist`).
const BUILTIN_RULES: &[BuiltinRule] = &[
    BuiltinRule {
        category: Category::GodotCompat,
        parts: &["Standard", "Material3D"],
        case_sensitive: true,
        word_boundary: true,
        reason: "dropped Godot scene DOM type",
    },
    BuiltinRule {
        category: Category::GodotCompat,
        parts: &["gd", "shader"],
        case_sensitive: false,
        word_boundary: true,
        reason: "dropped Godot shader compatibility layer",
    },
    BuiltinRule {
        category: Category::RestrictedMarker,
        parts: &["DO NOT ", "PUBLISH"],
        case_sensitive: false,
        word_boundary: false,
        reason: "explicit non-public marker",
    },
    BuiltinRule {
        category: Category::RestrictedMarker,
        parts: &["CONFI", "DENTIAL"],
        case_sensitive: false,
        word_boundary: true,
        reason: "explicit confidentiality marker",
    },
];

const TEXT_EXTENSIONS: &[&str] = &[
    "rs",
    "toml",
    "md",
    "yml",
    "yaml",
    "json",
    "wgsl",
    "slang",
    "glsl",
    "hlsl",
    "txt",
    "sh",
    "py",
    "js",
    "cjs",
    "mjs",
    "ts",
    "css",
    "html",
    "xml",
    "csv",
    "cfg",
    "ini",
    "lock",
    "dockerfile",
];

fn is_known_text_file(path: &Path) -> bool {
    if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
        let lower = name.to_ascii_lowercase();
        if matches!(
            lower.as_str(),
            "dockerfile"
                | "makefile"
                | ".gitignore"
                | ".gitattributes"
                | ".editorconfig"
                | "license"
                | "license-mit"
                | "license-apache"
        ) {
            return true;
        }
    }
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| TEXT_EXTENSIONS.contains(&ext.to_ascii_lowercase().as_str()))
}

fn compile_builtin_rules() -> Vec<CompiledRule> {
    BUILTIN_RULES
        .iter()
        .map(|r| {
            let needle: String = r.parts.concat();
            let needle_lower = needle.to_ascii_lowercase();
            CompiledRule {
                category: r.category,
                needle,
                needle_lower,
                case_sensitive: r.case_sensitive,
                word_boundary: r.word_boundary,
                reason: r.reason.to_string(),
            }
        })
        .collect()
}

/// Loads optional private/local denylist rules from a UTF-8 line-oriented file.
///
/// Format (one rule per non-empty, non-`#` line):
/// - `exact:<token>` — case-sensitive word-boundary match
/// - `ci:<token>` — case-insensitive word-boundary match
/// - `substr:<phrase>` — case-insensitive substring match
/// - `<token>` (bare line) — defaults to `ci:<token>`
fn load_denylist(path: &Path) -> Result<Vec<CompiledRule>, String> {
    let raw = fs::read_to_string(path).map_err(|e| {
        format!(
            "E-IP-CHECK: failed to read denylist `{}`: {e}",
            path.display()
        )
    })?;
    let mut out = Vec::new();
    for (idx, raw_line) in raw.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (case_sensitive, word_boundary, pattern) =
            if let Some(rest) = line.strip_prefix("exact:") {
                (true, true, rest.trim())
            } else if let Some(rest) = line.strip_prefix("ci:") {
                (false, true, rest.trim())
            } else if let Some(rest) = line.strip_prefix("substr:") {
                (false, false, rest.trim())
            } else {
                (false, true, line)
            };
        if pattern.is_empty() {
            return Err(format!(
                "E-IP-CHECK: empty denylist pattern at `{}:{}`",
                path.display(),
                idx + 1
            ));
        }
        out.push(CompiledRule {
            category: Category::ExternalDenylist,
            needle: pattern.to_string(),
            needle_lower: pattern.to_ascii_lowercase(),
            case_sensitive,
            word_boundary,
            reason: format!("matched external denylist `{}`", path.display()),
        });
    }
    if out.is_empty() {
        return Err(format!(
            "E-IP-CHECK: denylist `{}` contained 0 active rules",
            path.display()
        ));
    }
    Ok(out)
}

pub fn scan_workspace(root: &Path, denylist: Option<&Path>) -> Result<ScanReport, String> {
    if !root.is_dir() {
        return Err(format!(
            "E-IP-CHECK: root `{}` is not a directory",
            root.display()
        ));
    }

    let mut rules = compile_builtin_rules();
    if let Some(dl) = denylist {
        rules.extend(load_denylist(dl)?);
    }

    let mut files = Vec::new();
    let mut violations = Vec::new();
    let canonical_denylist = denylist.and_then(|p| fs::canonicalize(p).ok());
    collect_files(
        root,
        root,
        canonical_denylist.as_deref(),
        &rules,
        &mut files,
        &mut violations,
    )?;
    files.sort();

    let mut report = ScanReport {
        files_scanned: 0,
        binary_files_skipped: 0,
        violations,
    };

    for path in files {
        let rel = normalize_rel_path(root, &path);

        let known_text = is_known_text_file(&path);
        let prefix = read_prefix(&path, BINARY_PROBE_BYTES)?;
        let has_utf16_bom = prefix.starts_with(&[0xff, 0xfe]) || prefix.starts_with(&[0xfe, 0xff]);
        let has_nul = prefix.contains(&0);

        if has_utf16_bom || has_nul {
            if known_text {
                report.files_scanned += 1;
                report.violations.push(Violation {
                    path: rel,
                    line: 0,
                    col: 0,
                    category: Category::BinaryBypass,
                    matched: if has_utf16_bom {
                        "UTF-16 BOM".to_string()
                    } else {
                        "NUL byte".to_string()
                    },
                    reason: "known text/source file must be UTF-8 without NUL bytes or UTF-16 BOM"
                        .to_string(),
                });
                continue;
            }
            report.binary_files_skipped += 1;
            continue;
        }

        let bytes = fs::read(&path)
            .map_err(|e| format!("E-IP-CHECK: failed to read `{}`: {e}", path.display()))?;
        if bytes.contains(&0) {
            if known_text {
                report.files_scanned += 1;
                report.violations.push(Violation {
                    path: rel,
                    line: 0,
                    col: 0,
                    category: Category::BinaryBypass,
                    matched: "NUL byte".to_string(),
                    reason: "known text/source file contains embedded NUL byte".to_string(),
                });
                continue;
            }
            report.binary_files_skipped += 1;
            continue;
        }

        report.files_scanned += 1;
        let text = String::from_utf8_lossy(&bytes);
        scan_text(&rel, &text, &rules, &mut report.violations);
    }

    if report.files_scanned == 0 && report.violations.is_empty() {
        return Err(format!(
            "E-IP-CHECK: scanned 0 text files under `{}` (refusing vacuous pass)",
            root.display()
        ));
    }

    Ok(report)
}

fn read_prefix(path: &Path, limit: usize) -> Result<Vec<u8>, String> {
    let file = File::open(path)
        .map_err(|e| format!("E-IP-CHECK: failed to open `{}`: {e}", path.display()))?;
    let mut buf = Vec::with_capacity(limit.min(4096));
    file.take(limit as u64)
        .read_to_end(&mut buf)
        .map_err(|e| format!("E-IP-CHECK: failed to probe `{}`: {e}", path.display()))?;
    Ok(buf)
}

fn normalize_rel_path(root: &Path, path: &Path) -> String {
    let rel = path.strip_prefix(root).unwrap_or(path);
    let mut out = String::new();
    for (idx, comp) in rel.components().enumerate() {
        if idx > 0 {
            out.push('/');
        }
        match comp.as_os_str().to_str() {
            Some(s) => out.push_str(s),
            None => {
                // Unambiguous hex-escaped representation for non-UTF-8 OS path segments.
                out.push_str(&format!("{:?}", comp.as_os_str()));
            }
        }
    }
    out
}

fn collect_files(
    root: &Path,
    dir: &Path,
    canonical_denylist: Option<&Path>,
    rules: &[CompiledRule],
    out: &mut Vec<PathBuf>,
    violations: &mut Vec<Violation>,
) -> Result<(), String> {
    let mut entries: Vec<fs::DirEntry> = fs::read_dir(dir)
        .map_err(|e| {
            format!(
                "E-IP-CHECK: failed to read directory `{}`: {e}",
                dir.display()
            )
        })?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| {
            format!(
                "E-IP-CHECK: failed to inspect entry in `{}`: {e}",
                dir.display()
            )
        })?;

    entries.sort_by_key(|e| e.file_name());

    let at_root = dir == root;
    for entry in entries {
        let path = entry.path();
        let name = entry.file_name();

        // Skip `.git` whether directory (normal repo) or file (git worktree).
        if name == ".git" {
            continue;
        }

        let ft = entry.file_type().map_err(|e| {
            format!(
                "E-IP-CHECK: failed to read file type for `{}`: {e}",
                path.display()
            )
        })?;

        if ft.is_symlink() {
            let rel = normalize_rel_path(root, &path);
            violations.push(Violation {
                path: rel,
                line: 0,
                col: 0,
                category: Category::SymlinkForbidden,
                matched: "symlink".to_string(),
                reason: "symlinks are forbidden inside the clean-room workspace".to_string(),
            });
            continue;
        }

        if at_root && ft.is_file() && name == ".scrim-denylist" {
            continue;
        }

        let rel = normalize_rel_path(root, &path);
        let leaf = name.to_string_lossy();
        if ft.is_dir() {
            if (at_root && (name == "target" || name == ".scrim-out" || name == "ci-hashes"))
                || ((rel == "crates/scrim-platform/target"
                    || rel == "examples/outside/target"
                    || rel == "examples/web-three/wasm/target")
                    && is_valid_cargo_cachedir(&path, rules))
            {
                continue;
            }
            scan_path_segment(&rel, &leaf, rules, violations);
            collect_files(root, &path, canonical_denylist, rules, out, violations)?;
        } else if ft.is_file() {
            if let Some(dl) = canonical_denylist
                && fs::canonicalize(&path).ok().as_deref() == Some(dl)
            {
                continue;
            }
            scan_path_segment(&rel, &leaf, rules, violations);
            out.push(path);
        }
    }
    Ok(())
}

/// Returns true only when `dir/CACHEDIR.TAG` is a non-symlink regular file
/// matching Cargo's authentic Cache Directory Tagging Spec header (`<= 256`
/// bytes, valid UTF-8 without NULs, no extra non-comment lines, and clean under
/// all IP rules). Otherwise returns false so the directory is scanned normally.
fn is_valid_cargo_cachedir(dir: &Path, rules: &[CompiledRule]) -> bool {
    const SIG: &str = "Signature: 8a477f597d28d172789f06886806bc55";
    const CARGO_LINE: &str = "# This file is a cache directory tag created by cargo.";
    const INFO_PREFIX: &str = "# For information about cache directory tags see ";

    let tag = dir.join("CACHEDIR.TAG");
    let Ok(meta) = fs::symlink_metadata(&tag) else {
        return false;
    };
    if meta.file_type().is_symlink() || !meta.file_type().is_file() || meta.len() > 256 {
        return false;
    }
    let Ok(bytes) = fs::read(&tag) else {
        return false;
    };
    if bytes.len() > 256 || bytes.contains(&0) {
        return false;
    }
    let Ok(text) = std::str::from_utf8(&bytes) else {
        return false;
    };
    let lines: Vec<&str> = text.lines().collect();
    if lines.len() < 2 || lines[0] != SIG || lines[1] != CARGO_LINE {
        return false;
    }
    if !lines[2..]
        .iter()
        .all(|l| l.is_empty() || l.starts_with(INFO_PREFIX))
    {
        return false;
    }
    let mut tag_violations = Vec::new();
    scan_text("CACHEDIR.TAG", text, rules, &mut tag_violations);
    tag_violations.is_empty()
}

fn is_ident_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

fn check_word_boundaries(haystack: &str, start: usize, end: usize) -> bool {
    let before_ok = haystack[..start]
        .chars()
        .next_back()
        .is_none_or(|c| !is_ident_char(c));
    let after_ok = haystack[end..]
        .chars()
        .next()
        .is_none_or(|c| !is_ident_char(c));
    before_ok && after_ok
}

fn scan_path_segment(
    rel: &str,
    segment: &str,
    rules: &[CompiledRule],
    violations: &mut Vec<Violation>,
) {
    let seg_lower = segment.to_ascii_lowercase();
    for rule in rules {
        let (haystack, needle) = if rule.case_sensitive {
            (segment, rule.needle.as_str())
        } else {
            (seg_lower.as_str(), rule.needle_lower.as_str())
        };
        if let Some(pos) = find_rule_match(haystack, needle, rule.word_boundary, 0) {
            let matched = segment[pos..pos + needle.len()].to_string();
            violations.push(Violation {
                path: rel.to_string(),
                line: 0,
                col: 0,
                category: rule.category,
                matched,
                reason: format!("path segment: {}", rule.reason),
            });
        }
    }
}

fn scan_text(rel: &str, text: &str, rules: &[CompiledRule], violations: &mut Vec<Violation>) {
    for (idx, line) in text.lines().enumerate() {
        let line_no = idx + 1;
        let line_lower = line.to_ascii_lowercase();
        for rule in rules {
            let (haystack, needle) = if rule.case_sensitive {
                (line, rule.needle.as_str())
            } else {
                (line_lower.as_str(), rule.needle_lower.as_str())
            };

            let mut offset = 0usize;
            while let Some(byte_col) = find_rule_match(haystack, needle, rule.word_boundary, offset)
            {
                let char_col = haystack[..byte_col].chars().count() + 1;
                // `to_ascii_lowercase` preserves UTF-8 byte offsets 1:1.
                let matched = line[byte_col..byte_col + needle.len()].to_string();
                violations.push(Violation {
                    path: rel.to_string(),
                    line: line_no,
                    col: char_col,
                    category: rule.category,
                    matched,
                    reason: rule.reason.clone(),
                });
                offset = byte_col + needle.len();
            }
        }
    }
}

fn find_rule_match(
    haystack: &str,
    needle: &str,
    word_boundary: bool,
    mut offset: usize,
) -> Option<usize> {
    while offset < haystack.len() {
        let pos = haystack[offset..].find(needle)?;
        let start = offset + pos;
        let end = start + needle.len();
        if !word_boundary || check_word_boundaries(haystack, start, end) {
            return Some(start);
        }
        // Advance safely by one UTF-8 scalar value.
        let step = haystack[start..].chars().next().map_or(1, char::len_utf8);
        offset = start + step;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("system clock after epoch")
                .as_nanos();
            let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "scrim-xtask-ipcheck-{tag}-{}-{nanos}-{seq}",
                std::process::id()
            ));
            fs::create_dir(&path).expect("create unique temp dir");
            Self(path)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn clean_directory_passes() {
        let dir = TempDir::new("clean");
        fs::write(dir.0.join("lib.rs"), "pub fn tick() -> u64 { 42 }\n").unwrap();
        let report = scan_workspace(&dir.0, None).unwrap();
        assert_eq!(report.files_scanned, 1);
        assert!(report.violations.is_empty());
    }

    #[test]
    fn empty_or_binary_only_directory_fails_closed() {
        let empty = TempDir::new("empty");
        let err = scan_workspace(&empty.0, None).unwrap_err();
        assert!(err.contains("E-IP-CHECK"));
        assert!(err.contains("0 text files"));

        let bin_only = TempDir::new("bin-only");
        fs::write(bin_only.0.join("blob.bin"), [0u8, 1, 2, 3]).unwrap();
        let err = scan_workspace(&bin_only.0, None).unwrap_err();
        assert!(err.contains("E-IP-CHECK"));
        assert!(err.contains("0 text files"));

        let missing = empty.0.join("does-not-exist");
        let err = scan_workspace(&missing, None).unwrap_err();
        assert!(err.contains("not a directory"));
    }

    #[test]
    fn detects_builtin_rules_case_insensitively_and_multiple_per_line() {
        let dir = TempDir::new("builtin");
        let l1 = [
            "let a = \"",
            "Standard",
            "Material3D\"; // ",
            "Standard",
            "Material3D\r\n",
        ]
        .concat();
        let l2 = ["// café ", "Gd", "Shader and ", "DO NOT ", "publish\r\n"].concat();
        fs::write(dir.0.join("sample.rs"), format!("{l1}{l2}")).unwrap();

        let report = scan_workspace(&dir.0, None).unwrap();
        assert_eq!(report.files_scanned, 1);
        assert_eq!(report.violations.len(), 4);
        assert_eq!(report.violations[0].line, 1);
        assert_eq!(report.violations[1].line, 1);
        assert_eq!(report.violations[2].line, 2);
        // `// café ` is 8 chars (including accented é), so column is 9 (char-based, not byte-based).
        assert_eq!(report.violations[2].col, 9);
        assert_eq!(report.violations[2].matched, ["Gd", "Shader"].concat());
        assert_eq!(report.violations[3].category, Category::RestrictedMarker);
    }

    #[test]
    fn enforces_word_boundaries_and_external_denylist() {
        let dir = TempDir::new("denylist");
        let dl_path = dir.0.join("private.denylist");
        fs::write(
            &dl_path,
            "# comment\nexact:foo_legacy\nci:secret_token\nsubstr:forbidden phrase\n",
        )
        .unwrap();

        // Word-boundary non-matches must NOT false-positive.
        fs::write(
            dir.0.join("ok.rs"),
            "let dev_foo_legacy = 1;\nlet my_secret_token_v2 = 2;\nlet x = \"mygdshader\";\n",
        )
        .unwrap();
        let clean = scan_workspace(&dir.0, Some(&dl_path)).unwrap();
        assert!(clean.violations.is_empty(), "{:?}", clean.violations);

        // Exact token, case-insensitive token, and substring phrase MUST trigger.
        fs::write(
            dir.0.join("bad.rs"),
            "use foo_legacy::Sim;\nlet s = SECRET_TOKEN;\n// Forbidden Phrase here\n",
        )
        .unwrap();
        let bad = scan_workspace(&dir.0, Some(&dl_path)).unwrap();
        assert_eq!(bad.violations.len(), 3);
        assert!(
            bad.violations
                .iter()
                .all(|v| v.category == Category::ExternalDenylist)
        );
    }

    #[test]
    fn scans_relative_paths_and_directory_names() {
        let dir = TempDir::new("paths");
        let bad_dir = dir.0.join(["my_", "gd", "shader"].concat());
        // Word boundary around `_` doesn't split `my_gdshader`; use a path segment with `/` boundary.
        let seg_dir = dir.0.join(["gd", "shader"].concat());
        fs::create_dir(&bad_dir).unwrap();
        fs::create_dir(&seg_dir).unwrap();
        fs::write(seg_dir.join("empty.rs"), "// clean content\n").unwrap();

        let report = scan_workspace(&dir.0, None).unwrap();
        assert!(
            report
                .violations
                .iter()
                .any(|v| v.line == 0 && v.category == Category::GodotCompat),
            "expected path-level violation, got {:?}",
            report.violations
        );
    }

    #[test]
    fn rejects_nul_and_utf16_in_text_files_but_skips_opaque_binaries() {
        let dir = TempDir::new("binary-bypass");

        // Opaque binary with NUL is skipped cleanly.
        let mut bin = vec![0u8, 1, 2, 3];
        bin.extend_from_slice(["Standard", "Material3D"].concat().as_bytes());
        fs::write(dir.0.join("texture.bin"), bin).unwrap();

        // Known source file with stray NUL MUST fail with BinaryBypass.
        let mut smuggled = b"fn main() {}\n".to_vec();
        smuggled.push(0);
        for name in ["smuggled.rs", "runner.cjs", "module.mjs"] {
            fs::write(dir.0.join(name), &smuggled).unwrap();
        }

        // Known text extension (.md) with UTF-16 LE BOM MUST fail with BinaryBypass.
        fs::write(dir.0.join("utf16.md"), [0xff, 0xfe, b'h', 0, b'i', 0]).unwrap();

        let report = scan_workspace(&dir.0, None).unwrap();
        assert_eq!(report.binary_files_skipped, 1);
        assert_eq!(report.violations.len(), 4);
        assert!(
            report
                .violations
                .iter()
                .all(|v| v.category == Category::BinaryBypass)
        );
    }

    #[test]
    fn skips_root_build_dirs_and_worktree_git_file_but_scans_nested_dirs() {
        let dir = TempDir::new("skip-rules");
        let forbidden = ["Standard", "Material3D"].concat();

        // Worktree `.git` file (regular file, not dir) must be skipped.
        fs::write(dir.0.join(".git"), format!("gitdir: /tmp/{forbidden}\n")).unwrap();
        // Root target/ and .scrim-out/ skipped.
        fs::create_dir(dir.0.join("target")).unwrap();
        fs::write(dir.0.join("target/a.rs"), &forbidden).unwrap();
        fs::create_dir(dir.0.join(".scrim-out")).unwrap();
        fs::write(dir.0.join(".scrim-out/b.rs"), &forbidden).unwrap();

        // Nested src/target/ and src/.scrim-out/ MUST still be scanned.
        fs::create_dir_all(dir.0.join("src/target")).unwrap();
        fs::write(dir.0.join("src/target/real.rs"), &forbidden).unwrap();
        fs::create_dir_all(dir.0.join("src/.scrim-out")).unwrap();
        fs::write(dir.0.join("src/.scrim-out/real2.rs"), &forbidden).unwrap();

        // Invalid UTF-8 byte before match in a text file must still be scanned.
        let mut latin1 = vec![0xffu8, b' '];
        latin1.extend_from_slice(forbidden.as_bytes());
        fs::write(dir.0.join("latin1.rs"), latin1).unwrap();

        let report = scan_workspace(&dir.0, None).unwrap();
        assert_eq!(report.files_scanned, 3);
        assert_eq!(report.violations.len(), 3);
    }

    #[cfg(unix)]
    #[test]
    fn rejects_symlinks_without_looping() {
        use std::os::unix::fs::symlink;

        let dir = TempDir::new("symlink");
        fs::write(dir.0.join("ok.rs"), "pub const X: u32 = 1;\n").unwrap();
        // Self-referential symlink must not loop AND must be flagged as forbidden.
        symlink(&dir.0, dir.0.join("loop_link")).unwrap();
        // Even a root symlink named `.scrim-denylist` must be caught as a symlink violation.
        symlink(dir.0.join("ok.rs"), dir.0.join(".scrim-denylist")).unwrap();

        let report = scan_workspace(&dir.0, None).unwrap();
        assert_eq!(report.files_scanned, 1);
        assert_eq!(report.violations.len(), 2);
        assert!(
            report
                .violations
                .iter()
                .all(|v| v.category == Category::SymlinkForbidden)
        );
    }

    #[test]
    fn load_denylist_rejects_empty_malformed_and_missing_files() {
        let dir = TempDir::new("bad-denylist");

        let empty = dir.0.join("empty.txt");
        fs::write(&empty, "").unwrap();
        assert!(load_denylist(&empty).is_err());

        let comments_only = dir.0.join("comments.txt");
        fs::write(&comments_only, "# only comments\n   \n").unwrap();
        assert!(load_denylist(&comments_only).is_err());

        let empty_pattern = dir.0.join("empty_pat.txt");
        fs::write(&empty_pattern, "exact:   \n").unwrap();
        assert!(load_denylist(&empty_pattern).is_err());

        assert!(load_denylist(&dir.0.join("missing.txt")).is_err());
    }

    #[test]
    fn outside_target_skip_requires_authentic_cargo_cachedir_tag() {
        let forbidden = ["Standard", "Material3D"].concat();
        let valid_tag = "Signature: 8a477f597d28d172789f06886806bc55\n# This file is a cache directory tag created by cargo.\n# For information about cache directory tags see https://bford.info/cachedir/\n";

        // (a) Missing CACHEDIR.TAG -> must scan and catch violation.
        let d_missing = TempDir::new("outside-no-tag");
        fs::create_dir_all(d_missing.0.join("examples/outside/target")).unwrap();
        fs::write(
            d_missing.0.join("examples/outside/target/leak.rs"),
            &forbidden,
        )
        .unwrap();
        let r_missing = scan_workspace(&d_missing.0, None).unwrap();
        assert_eq!(r_missing.violations.len(), 1);

        // (b) Empty 0-byte CACHEDIR.TAG -> must scan and catch violation.
        let d_empty = TempDir::new("outside-empty-tag");
        fs::create_dir_all(d_empty.0.join("examples/outside/target")).unwrap();
        fs::write(d_empty.0.join("examples/outside/target/CACHEDIR.TAG"), "").unwrap();
        fs::write(
            d_empty.0.join("examples/outside/target/leak.rs"),
            &forbidden,
        )
        .unwrap();
        let r_empty = scan_workspace(&d_empty.0, None).unwrap();
        assert_eq!(r_empty.violations.len(), 1);

        // (c) Tampered CACHEDIR.TAG containing a forbidden marker -> must scan and fail.
        let d_tamper = TempDir::new("outside-tamper-tag");
        fs::create_dir_all(d_tamper.0.join("examples/outside/target")).unwrap();
        fs::write(
            d_tamper.0.join("examples/outside/target/CACHEDIR.TAG"),
            format!("{valid_tag}# {forbidden}\n"),
        )
        .unwrap();
        let r_tamper = scan_workspace(&d_tamper.0, None).unwrap();
        assert!(!r_tamper.violations.is_empty());

        // (d) Symlinked CACHEDIR.TAG -> must NOT skip, must flag SymlinkForbidden.
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let d_sym = TempDir::new("outside-symlink-tag");
            fs::write(d_sym.0.join("ok.rs"), "pub const OK: u32 = 1;\n").unwrap();
            let real_tag = d_sym.0.join("real_tag.txt");
            fs::write(&real_tag, valid_tag).unwrap();
            fs::create_dir_all(d_sym.0.join("examples/outside/target")).unwrap();
            symlink(
                &real_tag,
                d_sym.0.join("examples/outside/target/CACHEDIR.TAG"),
            )
            .unwrap();
            let r_sym = scan_workspace(&d_sym.0, None).unwrap();
            assert!(
                r_sym
                    .violations
                    .iter()
                    .any(|v| v.category == Category::SymlinkForbidden),
                "expected SymlinkForbidden, got {:?}",
                r_sym.violations
            );
        }

        // (e) Authentic Cargo CACHEDIR.TAG -> safely skips Cargo artifacts in examples/outside/target
        //     and examples/web-three/wasm/target (while untagged examples/web-three/wasm/target is scanned).
        let d_wasm_missing = TempDir::new("web-three-wasm-no-tag");
        fs::create_dir_all(d_wasm_missing.0.join("examples/web-three/wasm/target")).unwrap();
        fs::write(
            d_wasm_missing
                .0
                .join("examples/web-three/wasm/target/leak.rs"),
            &forbidden,
        )
        .unwrap();
        let r_wasm_missing = scan_workspace(&d_wasm_missing.0, None).unwrap();
        assert_eq!(r_wasm_missing.violations.len(), 1);

        let d_valid = TempDir::new("outside-valid-tag");
        fs::write(d_valid.0.join("ok.rs"), "pub const OK: u32 = 1;\n").unwrap();
        for rel in [
            "crates/scrim-platform/target",
            "examples/outside/target",
            "examples/web-three/wasm/target",
        ] {
            fs::create_dir_all(d_valid.0.join(rel)).unwrap();
            fs::write(d_valid.0.join(rel).join("CACHEDIR.TAG"), valid_tag).unwrap();
            fs::write(d_valid.0.join(rel).join("dep.rs"), &forbidden).unwrap();
        }
        let r_valid = scan_workspace(&d_valid.0, None).unwrap();
        assert_eq!(r_valid.files_scanned, 1);
        assert!(r_valid.violations.is_empty());
    }

    #[test]
    fn real_workspace_is_clean() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("workspace root");
        let report = scan_workspace(root, None).expect("scan real workspace");
        assert!(report.files_scanned > 0);
        assert!(
            report.violations.is_empty(),
            "unexpected clean-room violations: {:?}",
            report.violations
        );
    }
}
