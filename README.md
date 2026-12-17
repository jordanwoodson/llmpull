# llmpull

Find, download and manage local models on an Apple Silicon Mac, across three places they live:

| Runtime | What it is | llmpull talks to it through |
|---|---|---|
| **LM Studio** | MLX and GGUF models, loaded by LM Studio's engines | LM Studio's SDK WebSocket (works with the local server switched off), and its models folder |
| **Ollama** | Ollama 0.40+, which runs MLX builds as well as GGUF | Ollama's HTTP API, ollama.com and its registry, and its models folder |
| **HF cache** | MLX models in `~/.cache/huggingface/hub`, for `mlx-lm` or your own code | The Hugging Face Hub directly, and the cache folder |

It replaces `lms-pull` and `ollama-pull`. In the full-screen app each of the three has a tab to itself:
what it has installed, where it can get more, and its health. The commands look across all three: what is
installed, what each offers for a model, in which format and quantization, and whether it fits this Mac's
memory. One queue downloads for any of them.

Made for macOS on Apple Silicon. It runs on Linux as well, with these differences:

- **MLX runs on Apple Silicon only.** MLX builds are still listed, marked "can't run", and are never the
  pick: for an Ollama tag that comes both ways, that is the GGUF build (`gemma4:12b@llamacpp`).
- **Ollama as a systemd service.** Its models folder (`OLLAMA_MODELS`) and context length are read from
  `ollama.service`, since the service's environment is not your shell's. The service runs as its own user,
  which owns that folder: llmpull lists and downloads as usual, but a health fix that deletes files there is
  refused, and says so.
- **No desktop needed.** `o` opens with `xdg-open` when there is a desktop session and names the path or
  page when there is none. `y` copies with `wl-copy`, `xclip` or `xsel`, or through the terminal itself
  (OSC 52), which also works over SSH.

## Install

```sh
cargo install --path crates/llmpull
```

The binary lands in `$CARGO_HOME/bin`. Nothing else is installed and nothing runs in the background.

## The full-screen app

`llmpull` with no command opens it. Each runtime has a tab of its own, and nothing of another runtime is
ever in it; the download queue is the one thing they share. `1`–`4` or `tab` change tab, `←` `→` move
between a tab's sections, `?` shows every key.

| Tab | Key | Sections |
|---|---|---|
| **LM Studio** | `1` | Installed · Catalog · Hugging Face · Health |
| **Ollama** | `2` | Installed · Library · Community · Hugging Face · Health |
| **HF cache** | `3` | Installed · Hugging Face · Health |
| **Downloads** | `4` | The queue, for all runtimes. `space` stop or start, `x` remove, `[` `]` reorder, `+` `-` how many at once. It survives quitting; unfinished downloads come back stopped. |

| Section | What it is for |
|---|---|
| **Installed** | The runtime's models, with format, quantization, size, and whether each is loaded, broken, or has a newer build upstream. `l` load, `u` unload, `d` delete, `c` check for updates, `U` get the newer build. `/` filters as you type, `s` changes the sort. |
| **Catalog**, **Library**, **Community**, **Hugging Face** | The places the runtime can get models from: its own curated list, Ollama's community uploads (searched, never listed), and Hugging Face repositories in the formats the runtime takes. `/` searches as you type (a site is asked when the typing pauses); `⏎` keeps the search, `esc` clears it. `⏎` on a model shows the builds this runtime can get, with a ✶ on the one llmpull would pick for this Mac; `⏎` on a build queues it. |
| **Health** | Broken installs, abandoned downloads and leftovers in the runtime's storage, each with a fix (`⏎`, or `A` for all of them), beside the runtime's state and settings and this Mac's memory budget. |

Each tab wears its runtime's colour (LM Studio cyan, Ollama pink, the HF cache yellow, the queue purple)
in its borders, keys and highlights, and each list names its runtime in its top border, beside whatever
is typed into its filter or search. A tab's mark in the header says when its runtime isn't running (○)
and whether any model has a newer build (↑) or a problem (!). The app opens on the runtime it was last
showing.

On a terminal narrower than 80 columns (a phone) it shows one list at a time: tab names are shortened
(LMS, HF, Queue), lists keep only names and sizes with the rest in the lines under them, and opening a
model swaps the catalog for its builds until `esc`.

The app wears the Dracula palette. It draws only symbols that JetBrains Mono has, so with the terminal
set to that font nothing is borrowed from another one.

## Commands

For scripts, and for one-off jobs. Add `--json` to most of them.

```sh
llmpull ls                      # installed models
llmpull ps                      # models loaded in memory
llmpull search qwen             # the curated lists; --hf searches Hugging Face, --mlx / --gguf narrow it
llmpull show gemma4             # every build each runtime offers, and how each fits this Mac
llmpull get ollama:gemma4:12b   # download, with progress; several references download together
llmpull load gemma4 -c 16384    # load into memory with a context length
llmpull unload gemma4
llmpull rm gemma4:12b           # delete from disk
llmpull updates                 # compare installed models with what is published now
llmpull doctor                  # health check; --fix repairs what it can
llmpull status                  # memory budget and each runtime's state
```

A reference for `get` is what `show` prints under GET WITH: `ollama:gemma4:12b`,
`lmstudio:lmstudio-community/Qwen3.5-9B-MLX-8bit`, `hf:mlx-community/Qwen3.5-9B-8bit`. Without a runtime in
front, `owner/repo` goes to LM Studio and anything else to Ollama. `@quant` chooses a quantization
(`owner/repo@q4_k_m`); without it you get the best fit for this Mac. For an Ollama tag that has both an MLX
and a GGUF build, `@llamacpp` or `@mlx` chooses between them.

Colour is used only on a terminal, and never when `NO_COLOR` is set.

## Things to know

- **Deleting is permanent.** `rm`, `d` in the app and every fix of the health check remove files for good,
  after asking. Nothing goes to the Trash.
- **Does it fit?** The budget is what Metal lets one app use (`recommendedMaxWorkingSetSize`, or
  `iogpu.wired_limit_mb` when that is raised), not total RAM. On Linux it is the memory of the NVIDIA cards
  together, or three quarters of RAM when there are none. LM Studio's verdict is LM Studio's own
  estimate; the others are size × 1.15 + 0.75 GB.
- **Stopped downloads** resume in Ollama and the HF cache. LM Studio restarts the file that was in flight.
- **LM Studio has no delete API**, so llmpull removes the model's files itself and tidies the empty folders.
- **Ollama deletes by name.** If both the MLX and the GGUF build of one tag are installed, deleting one
  removes both.
- **The HF cache holds more than MLX models.** Only repositories that are MLX models are listed, and
  nothing else in the cache is ever touched. Deleting a model also removes its files from
  `huggingface_hub`'s shared blob store, but only those no other repository links to.
- **Ollama has no catalog API.** Its library is read from ollama.com and the registry, so sizes of some tags
  are the page's rounded figures and "updated" is approximate.
- **Private Hugging Face repositories** are not supported yet. Gated ones use `$HF_TOKEN` or the token
  `hf auth login` saved.

## Layout

```
crates/core       shared types, the Provider trait, hardware and fit, Hugging Face API, formatting
crates/lmstudio   LM Studio adapter
crates/ollama     Ollama adapter
crates/hfcache    Hugging Face cache adapter, with its own downloader
crates/llmpull    the binary: full-screen app, commands, download queue
```

Each adapter implements `Provider` (`crates/core/src/provider.rs`) and has an `examples/probe.rs` that
calls one method against the real runtime and prints the result as JSON.

```sh
cargo test --workspace      # offline; nothing touches the runtimes or the network
cargo run -p llmpull -- --demo    # the app on made-up data
```

State (the queue, the sort orders, the tab last open) is in `~/Library/Application Support/llmpull`; cached catalog pages are in
`~/Library/Caches/llmpull`. On Linux they are `$XDG_STATE_HOME/llmpull` (`~/.local/state/llmpull`) and
`$XDG_CACHE_HOME/llmpull` (`~/.cache/llmpull`). `$LLMPULL_STATE_DIR` and `$LLMPULL_CACHE_DIR` move either one.
