# llmpull Codebase Audit

Full line-by-line review of all 64 source, config, and documentation files (~20,347 lines) across all five workspace crates (`llmpull-core`, `llmpull-hfcache`, `llmpull-lmstudio`, `llmpull-ollama`, and `llmpull`).

## Overall Impression

Unusually clean Rust: clear crate boundaries, strong safety guards and path confinement around permanent file deletion, offline fixture-based tests and local test servers, and thoughtful UX touches (such as the JetBrains Mono glyph test and Dracula palette). Below are the concrete bugs, edge cases, efficiency bottlenecks, polish items, and feature recommendations found across the repo.

---

## 1. Bugs & Correctness Issues

1. **Pressing `U` (update) in Library breaks for most Ollama models and never clears the `↑` badge**
   - Locations: `crates/llmpull/src/tui/app.rs` (lines 1061–1068, 768–770)
   - `U` calls `provider.resolve(&item.reference, Some(&item.quant.label))`. For bare Ollama tags like `gemma3:270m` (`quant.label = "Q8_0"`) or `gemma4:12b` (`NVFP4`), `builds::pick` sees the tag row has an empty `quant.label`, rejects the anchor, and either fails with `"ollama.com has no Q8_0 build of gemma3:270m"` or resolves to a different tag (`gemma4:12b-mlx` instead of `gemma4:12b`). `item.reference` already identifies the exact installed build for Ollama, LM Studio GGUFs, and HF cache—pass `None` for `quant`.
   - After an update finishes downloading, `Event::Installed` skips `check_updates` because `updates_checked` already contains the runtime, leaving the `↑` indicator lit for the rest of the session.

2. **Discover's `↓` (queued) indicator is wrong for both LM Studio and Ollama**
   - Location: `crates/llmpull/src/tui/ui.rs` (line 420)
   - `j.build.reference.to_lowercase().starts_with(&c.id.to_lowercase())` never matches LM Studio curated builds (`card.id` is `gemma-4`, `build.reference` is `lmstudio-community/gemma-4-12B-it-MLX-8bit`) and false-positives on Ollama prefixes (queueing `gemma4:12b` marks `gemma` as queued because `"gemma4:12b".starts_with("gemma")`). Match by family key or exact prefix + `:` / `/`.

3. **LM Studio `doctor` misses corrupt single-file GGUFs that `installed()` marks Broken**
   - Locations: `crates/lmstudio/src/files.rs` (lines 500–518 vs. 168–183)
   - `gguf_problem` checks `starts_with_gguf_magic`, so a truncated or HTML-error single `.gguf` shows as `Broken` in Library with `"4 has the fix"`. However, `scan_repository` only inspects split GGUFs (`if expected.len() > 1`), so System/Doctor reports zero findings.

4. **Atomic temp-file collision on concurrent writes**
   - Locations: `crates/core/src/store.rs` (lines 35–47), `crates/hfcache/src/layout.rs` (lines 177–196), `crates/ollama/src/lib.rs` (lines 216–220)
   - `write_atomic` and `symlink_atomic` use `.<pid>.tmp` with no per-call uniqueness. Two concurrent async tasks writing the same cache file (notably Ollama's shared `ollama-formats.json`, which also does an unlocked read-modify-write in `site_builds`) race on the same temp file and can corrupt or fail rename. Use a monotonic `AtomicU64` suffix (`format!(".{pid}.{seq}.tmp")`) and guard `ollama-formats.json` (or store per-model).

5. **Key repeat is broken in modern macOS terminals (Ghostty, Kitty, WezTerm, iTerm2 CSI u)**
   - Location: `crates/llmpull/src/tui/mod.rs` (line 47)
   - Filtering `key.kind == KeyEventKind::Press` drops `KeyEventKind::Repeat`, so holding `j`/`k`/Backspace stops moving after a single step. Use `matches!(key.kind, KeyEventKind::Press | KeyEventKind::Repeat)`.

6. **`pick_best` penalizes `Q8_K_M`/`Q8_K_L`/`Q8_K_XL` below `Q4_0`, and disagrees with `lmstudio::choose::best`**
   - Locations: `crates/llmpull/src/families.rs` (lines 117–129), `crates/lmstudio/src/choose.rs` (lines 96–118), `crates/ollama/src/builds.rs` (line 329)
   - `families::pick_best` uses `bits <= 8.6` as the 8-bit cutoff, forgetting `quant::bits` returns `8.85` (`Q8_K_M`), `8.92` (`Q8_K_L`), and `8.97` (`Q8_K_XL`), dropping their score to `~3.91` (worse than `Q4_0` at `4.5`). Cutoff should be `< 10.0` (or `< 12.0` like `choose::sensible_precision`).
   - When nothing fits `Fit::Full` and the best available is `Fit::Tight`, `pick_best` picks the **largest** `Tight` model (closest to OOM), while `choose::best` picks the **smallest** `Tight`/`Partial` model.
   - `ollama::builds::pick_hf` has no full-precision cap at all, so if `Q4_K_M` is absent it picks `F16`/`BF16` over `Q8_0`.

7. **`is_installed` false-positives on dual-runner Ollama builds**
   - Location: `crates/llmpull/src/tui/app.rs` (lines 575–584)
   - For `gemma4:e4b@llamacpp` (alias `latest`), `rsplit_once(':')` strips `@llamacpp` and checks `ollama:gemma4:latest`. If only the MLX `gemma4:latest` is installed, the GGUF build is wrongly marked installed (`✓`) and refused when queued. Preserve `@runner` when checking aliases.

8. **`split_runtime` mangles model names when `--runtime` is explicitly passed**
   - Location: `crates/llmpull/src/cli.rs` (lines 69–75)
   - `llmpull rm --runtime ollama mlx:latest` still strips `mlx:` because `Runtime::parse("mlx")` matches `HfCache` even when `given` is already `Some(Runtime::Ollama)`. Only strip a prefix when `given.is_none()` (or `given == Some(parsed)`).

9. **`llmpull get` progress bar smears on narrow terminals & exits `1` instead of `130` on Ctrl-C**
   - Location: `crates/llmpull/src/cli.rs` (lines 422–458)
   - `redraw` emits ~100+ chars per job and moves up `\x1b[{previous}A` assuming 1 line per job; any line wrap smears progress bars down the screen. Query terminal width or truncate the status tail.
   - On Ctrl-C, `cli::get` returns `Error::other("stopped...")` instead of printing the resume hint and returning `Error::Cancelled`, bypassing `main.rs`'s exit code `130`.

10. **Path, parser, and quantization edge cases**
    - **`params_from_name` misparses 1M-context models** (`crates/core/src/quant.rs`, lines 77–88): `"Qwen2.5-7B-Instruct-1M"` takes the last match (`"1m"`) and overwrites `"7b"`. Prefer `b` over `m` (or ignore `1m`/`2m` when a `*b` size was already found).
    - **`hf::repo_id` and `ollama::ModelName::parse` accept `.` and `..`** (`crates/core/src/hf.rs`, line 126; `crates/ollama/src/names.rs`, line 94): reject `.` and `..` as `lmstudio::choose::valid_part` already does.
    - **`hfcache::Layout::repo_of_folder` corrupts repos containing `--`** (`crates/hfcache/src/layout.rs`, lines 60–63): `rest.replace("--", "/")` turns `models--org--foo--bar` into `org/foo/bar`. `rest.split_once("--")` preserves `--` in repo names and rejects malformed single-part folders.
    - **`quant::quality` hardcodes `"distilled 4-bit (DWQ)"`** for 5/6/8-bit DWQ models (`crates/core/src/quant.rs`, lines 257–260), and `MLX_FLOAT` misses `FP8`/`F8`/`FP4` and two-digit `MXFP16` (`crates/core/src/quant.rs`, line 31).

11. **Cancellation, retry, and error-handling edge cases in adapters**
    - **LM Studio WebSocket `routes.calls` leak on cancellation** (`crates/lmstudio/src/protocol.rs`, lines 294–314): when `call_within` is dropped by `tokio::select!` (as in `download::attempt`), line 312 never runs, leaving stale entries in `routes.calls`. Use a small `Drop` guard.
    - **HF cache `fetch_file` doesn't reset retry count on forward progress** (`crates/hfcache/src/download.rs`, lines 328–348): unlike LM Studio's downloader, a large shard on a flaky connection that drops 6 times (making GBs of progress each time) fails permanently. Reset `tries = 0` and `pause = self.retry_pause` whenever `arrived > 0`. Also ignore `ErrorKind::NotFound` on `remove_file(&partial)` at line 380.
    - **LM Studio `updates()` swallows offline/network errors** (`crates/lmstudio/src/lib.rs`, lines 283–309): returns `Ok([(id, Unknown), ...])` even when offline or rate-limited, unlike `hfcache` and `ollama` which propagate `Err` when nothing could be checked.
    - **Ollama `Provider` mutating methods don't validate `runtime == Runtime::Ollama`** (`crates/ollama/src/lib.rs`, lines 602–683), unlike `HfCache` and `LmStudio`.
    - **HF cache `shared::rewrite_manifest` forces `0o666` world-writable permissions** (`crates/hfcache/src/shared.rs`, line 192), bypassing `umask`.
    - **HF cache `updates` can print `"changed now ago"`** (`crates/hfcache/src/lib.rs`, line 248) when `relative_time` returns `"now"` (contrast `crates/llmpull/src/tui/ui.rs`, line 494, which handles `"now"` properly).

---

## 2. Potential Panics & Terminal Layout Hazards

1. **Overflow panic in `Modal::Context`** (`crates/llmpull/src/tui/app.rs`, line 1469): typing `99999999999999999k` panics on `n * 1024` in debug builds (and wraps in release). Use `checked_mul(1024)` and also support `m` for `1m` context.
2. **Overflow panic in Ollama `site::parse_age`** (`crates/ollama/src/site.rs`, line 195): `now - unit * count` panics if HTML matches a huge number of years. Clamp `count` (e.g. `1..=10_000`).
3. **`Modal::Help` is unscrollable and clips on `< 39`-row terminals** (`crates/llmpull/src/tui/ui.rs`, lines 924–937): `HELP` is 37 lines tall; on standard 24–30 row terminals, Discover, Downloads, and System keys are cut off completely.
4. **Narrow-terminal clipping in header & confirm modal** (`crates/llmpull/src/tui/ui.rs`, lines 103, 880–882): the right-side header (~68 cols) squeezes the left tabs down to 10 cols on an 80-col window, and `Modal::Confirm` calculates `wrapped` against the unclamped `width` rather than `area.width`, clipping the `y / n` line on narrow screens.
5. **`ellipsize` counts Unicode scalars (`chars().count()`), not terminal cell width** (`crates/core/src/fmt.rs`, lines 148–158), even though `unicode-width` is already in `Cargo.lock` and used in `cli.rs`.
6. **`Hardware::gpu_budget()` can exceed `hw.ram`** if `iogpu.wired_limit_mb` is configured above physical RAM (`crates/core/src/hardware.rs`, lines 40–49), which would also fail the `reads_this_mac` test. Clamp `.min(self.ram)`.

---

## 3. Performance & Efficiency

1. **Silent startup storm: auto-update check hashes tens of GBs of LM Studio models on TUI launch**
   - Locations: `crates/llmpull/src/tui/app.rs` (lines 768–770), `crates/lmstudio/src/lib.rs` (lines 283–309)
   - Every TUI launch immediately runs `updates()` for all 3 runtimes. For LM Studio models absent from `download-jobs-info.json`, that triggers `hf::repo` plus full-file SHA-256 hashing of multi-GB weights on disk right at startup, and fetches the same HF repo repeatedly when multiple GGUF quants come from one repo.
   - **Recommendation**: Make startup update checks opt-in (or skip disk-hashing unless the user explicitly presses `c` / runs `llmpull updates`), and deduplicate `hf::repo` calls per repo inside `LmStudio::updates()`.

2. **LM Studio cold catalog fires ~56 HTTP requests up front**
   - Location: `crates/lmstudio/src/lib.rs` (lines 465–469)
   - On cold cache or `R`, `catalog()` fetches `lmstudio.ai/models` and eagerly scrapes all ~55 individual family pages just for the `MLX`/`GGUF` badge. Return the catalog immediately and populate `formats` lazily (as Ollama does via `ollama-formats.json`), or fetch family formats in the background after the list renders.

3. **Ollama `search()` unconditionally fetches 5 pages**
   - Location: `crates/ollama/src/lib.rs` (lines 535–556)
   - Even when page 1 has 0 or 3 results, it fires 5 requests. Fetch page 1 first and stop early when a page returns empty or fewer results than a full page.

4. **TUI wastes battery & runs syscalls during `draw()`**
   - Locations: `crates/llmpull/src/tui/mod.rs` (lines 73–86), `crates/llmpull/src/tui/ui.rs` (lines 419–420, 745)
   - Redraws the full frame 4×/second even when idle. Track a `dirty` flag (or slow the ticker to 1s when no spinner/active download is running).
   - `draw_system` invokes `hardware::disk_free(dir)` (`statvfs` syscall) per runtime on every single frame draw. Cache free space in `App` on the periodic refresh.
   - `draw_discover_list` scans `all_installed()` and allocates `family()` strings for every family row on every frame. Precompute a `HashSet<String>` of installed family keys whenever `installed` changes.

5. **`Store::diagnose` is $O(N^2)$ disk reads in Ollama**
   - Location: `crates/ollama/src/store.rs` (lines 351, 411–415)
   - `only_used_by` re-reads every manifest file and child blob for every broken/dangling entry. Build a `HashMap<String, usize>` refcount of blobs once in $O(N)$.

6. **Sequential network calls in CLI**
   - Location: `crates/llmpull/src/cli.rs` (lines 242–244, 273–289, 495–517)
   - `cli::search --hf` runs MLX and GGUF HF searches sequentially instead of in parallel.
   - `cli::updates` checks the 3 runtimes sequentially instead of via `join_all`.
   - `cli::show owner/repo` fetches both curated catalogs before checking `hf::repo_id(model)` (and cannot show Ollama community models like `user/model`).

7. **Zombie child processes from `open`**
   - Location: `crates/llmpull/src/tui/app.rs` (lines 1072, 1111)
   - Dropping `std::process::Command::new("open")...spawn()` leaves zombie processes until `llmpull` exits. Spawn via `tokio::process::Command` and `.wait()` in a detached task (same for `pbcopy` so it never blocks the UI thread).

8. **Unused dependencies in `crates/core/Cargo.toml`**
   - Location: `crates/core/Cargo.toml` (lines 10–20)
   - `futures-util`, `objc2`, and `objc2-foundation` are not imported anywhere in `crates/core/src/`, and `tokio` enables 7 features when `core` only uses `sync`.

---

## 4. Code Quality & UX Polish

- **De-duplicate HTML entity unescaping & `strip_prefix_ignoring_case`**: Both are duplicated between `lmstudio/src/site.rs` and `ollama/src/site.rs` / `ollama/src/lib.rs`, and have already drifted (`ollama`'s `unescape` misses uppercase `&#X27;`). Move into `llmpull-core`.
- **Feedback on download failure & update checks in TUI**:
  - When a download fails in the background while on another tab, emit a `Level::Bad` toast and call `self.save()` (`crates/llmpull/src/tui/app.rs`, lines 822–833).
  - Pressing `c` (check updates) should increment `self.pending`, surface errors from `Event::Updates` instead of silently ignoring `Err`, and toast a summary when done (`crates/llmpull/src/tui/app.rs`, lines 834–840).
- **Quit teardown message**: In `crates/llmpull/src/tui/mod.rs` (lines 87–103), `ratatui::restore()` runs before the up-to-4s drain wait, so quitting while downloading hangs silently at a blank prompt. Print `"Stopping downloads…"` to stderr if `busy() > 0`.
- **Discover search should match descriptions**: Typing `"coding"`, `"Google"`, or `"Alibaba"` in Curated currently misses models whose title doesn't contain those words (`crates/llmpull/src/tui/app.rs`, line 647; `crates/llmpull/src/cli.rs`, line 247).
- **Memory unit consistency**: `cli::ps` uses decimal `human_bytes` for loaded memory (`crates/llmpull/src/cli.rs`, line 218) while `cli::status` and `ollama::info` use binary `human_memory`. Standardize on `human_memory` for RAM/VRAM and `human_bytes` for disk/network.
- **Unify "pick best" logic**: Keep one shared recommendation function in `llmpull-core` (or document why `show`'s `✶` differs from `get`'s default) so `llmpull show` and `llmpull get` never disagree.
- **Guard `Queue::remove` + immediate re-add**: Track an active-cancel set by `build.key()` so quickly toggling a build off and back on in Discover doesn't start a new LM Studio download while the old cancel's `remove_leftovers` is still deleting files in the same folder.

---

## 5. New Features (Taste-Driven Recommendations)

1. **Private Hugging Face repo support**: `hf::repo` (`crates/core/src/hf.rs`, lines 190–224) intentionally omits `hf::token()`. Sending `Bearer <token>` on `huggingface.co` API calls (reqwest strips `Authorization` on cross-host CDN redirects) immediately unlocks private MLX repos and gated-repo metadata.
2. **Context-aware memory fit**: `fit::needed_memory` currently assumes a fixed `1.15x + 0.75 GB` overhead. Adding optional `--context` (or quick context presets in the `L` load modal showing estimated KV-cache + weights vs. current free memory) is especially useful on 32–128 GB Macs at 64k–256k context.
3. **Cross-runtime duplicate & disk-bloat view**: Highlighting cross-runtime duplicates (same family + similar param size across LM Studio, Ollama, and HF cache) in Library or as an `Info` finding in `doctor` directly solves multi-runtime disk bloat.
4. **Volume-aware disk-space preflight for LM Studio & Ollama**: `hfcache` already checks `disk_free` before starting (`crates/hfcache/src/download.rs`, lines 177–185). Doing the same preflight in `Queue::add` (summing all queued + active jobs targeting the same volume) prevents wasting bandwidth before failing with `ENOSPC`.
5. **CLI `llmpull update` command**: The TUI has `U` to pull newer builds and the CLI has `llmpull updates` to check them, but there is no `llmpull update [model | --all]` CLI command.
6. **Direct `llmpull show` support for Ollama community models & HF URLs**: Let `llmpull show user/model` fall back to Ollama community if HF returns 404 (mirroring `Ollama::resolve`'s `Target::Either`), and check `hf::repo_id` before fetching both catalogs.
7. **Live load progress for LM Studio**: LM Studio's `loadModel` WebSocket channel streams `{"type": "progress", "progress": 0.5}` packets (as seen in `crates/lmstudio/src/lib.rs`, line 701). Surfacing load progress in the footer toast makes loading large models feel much more responsive.
8. **Optional mouse scroll / tab-bar click in TUI**: Basic scroll wheel and tab-bar click support in `tui/mod.rs` is ~20 lines without disturbing the keyboard-first workflow.

---

## Suggested Order of Attack

1. **Quick correctness fixes**: `U` update resolution + clearing `↑` badge, Discover `↓` queued matching, `is_installed` `@runner` alias bug, `KeyEventKind::Repeat`, `write_atomic` unique temp suffix, `split_runtime` with `--runtime`, and LM Studio single-file GGUF magic check in `doctor`.
2. **Startup & responsiveness**: Stop auto-hashing LM Studio models on TUI launch, lazy-load LM Studio catalog formats, cache `disk_free` & installed family set out of `ui::draw`, and make `Modal::Help` scrollable.
3. **Polish & features**: Unify `pick_best` / 8-bit threshold, send `hf::token()` in `hf::repo`, add `llmpull update`, and add volume-aware disk-space preflight in `Queue`.
