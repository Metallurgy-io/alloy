# Getting started

Alloy runs local model inference and an agent loop on Apple Silicon. Run `alloy` to set up the model and open chat in one terminal.

## Install

You need an Apple Silicon Mac, macOS 14 or newer, Homebrew, and Xcode 15 or
newer with the command-line and Metal compiler tools.

```bash
brew tap --custom-remote metallurgy-io/alloy https://github.com/Metallurgy-io/alloy.git
brew trust --formula metallurgy-io/alloy/alloy
brew install --formula metallurgy-io/alloy/alloy
alloy --version
```

Use the full three-part formula name for install, upgrade and uninstall. Homebrew resolves the short name `alloy` to `alloy-analyzer`. Launch the installed CLI with `alloy`.

The tap installs a preview built from a pinned source commit. The first build
can take several minutes. Homebrew manages the CLI's private Node runtime;
you do not need to change your shell's Node version. Installation does not
start Alloy or download a model.

For the latest repository source, use the [contributor setup](../README.md#contributor-checkout).

## Choose a model

Run guided setup and start the daemon:

```bash
alloy
```

The first interactive launch asks you to choose a model. Run `alloy setup`
to switch later. Use the arrow keys and Enter to choose a model, or type to
filter. **Tab** cycles through All models, Installed and Hugging Face. **Ctrl F**
opens Hugging Face directly. Search by name or paste `owner/model@revision`.
In a plain terminal, use **H** for Hub search or **A** for the full list.

All models shows both installed weights and models available for download.
Text chat runs the native model without agent tools. Tool-enabled sessions
still require the regular agent checks. A distribution with a build-pinned
qualification catalog also enforces that catalog for text chat.
The picker compares known weight sizes with half of the current
host’s memory, leaving the rest for the runtime and other applications. This
is a planning estimate. The daemon still checks actual memory at launch.

Discovery checks the configured directory, its siblings, the model library
under your home directory and `ALLOY_MODELS_ROOT`. It does not scan disks.
Look for Inkling in All models or search Hugging Face for Qwen4.
The Qwen4 text decoder is experimental. Setup can prepare the files but
will keep your current chat selection.

For a dense MLX Qwen3 checkpoint, use
`alloy setup --hf mlx-community/Qwen3-8B-4bit --download`. Alloy resolves the
revision once, pins runtime files and reuses the installed copy offline.
Set `ALLOY_MODELS_ROOT` to choose the model volume. When prompted,
enter an existing model directory, choose `download`, or choose `cancel`.
Alloy checks the model's files and hashes before saving its settings.

You can also configure the model separately:

```bash
alloy setup --artifact /path/to/qwen3-4b-4bit
```

Or explicitly download it:

```bash
alloy setup --download
```

`setup` saves settings and exits. Run `alloy` afterward. Existing model
directories are never overwritten. Downloads use the pinned model revision
and verify each file before making it available.

For scripts, provide a valid local model or an explicit `--download` option.
Noninteractive commands do not wait for a setup prompt.

## Start a conversation

Run `alloy` and type in the composer. Use Page Up and Page Down to scroll,
`/help` for shortcuts, or `/clear` to clear the view. Ctrl+D exits chat and stops a daemon
started by this session. A compatible existing daemon is reused and stays running.

To send one message and exit:

```bash
alloy -m "Explain what a KV cache does."
```

Chat streams text as the model generates it. The first response can take
longer while the model loads. Progress and warnings appear on stderr; model
text appears on stdout.

To reconnect to a saved session, run `alloy chat --resume SESSION_ID`.
The CLI reads its history and continues using that session. An explicitly
paused session must be reactivated separately through the API.

Ctrl+C in the `start` terminal stops the daemon it owns. If Alloy reused an
existing compatible daemon, that daemon keeps running. Start one daemon per
socket and wait for its ready message before connecting clients.

## Monitor the system

```bash
alloy monitor
```

The monitor shows host activity even when the daemon is offline. It does not
start a daemon or download a model. See the [monitor guide](monitor.md) for
options and measurement details.

## Settings and data

Settings and default session, socket and cache paths use `~/.alloy/`. Set
`ALLOY_CONFIG_DIR` to choose another configuration directory, and use the same
value in each terminal. Model files can live elsewhere; setup records their
location.

The CLI communicates with the daemon through a local Unix socket. Current
source builds also support optional tool access configured at startup; see
[Tool configuration](tools/configuration.md) for the required build and setup.

## If something goes wrong

Run:

```bash
alloy doctor
```

`doctor` checks configuration, local model metadata and daemon readiness. It
reports what needs attention without downloading a model, starting a daemon
or changing settings. Add `--json` for structured output.

| Problem | What to check |
| --- | --- |
| Setup asks for a model | Choose a matching local directory or explicitly choose download. |
| Chat cannot connect | Run `alloy doctor` to check the configured socket and model. |
| The first response is taking time | Watch chat's stderr progress messages and the monitor's model-residency panel. |
| Native libraries or Metal are unavailable | Run `alloyd --check-native` and check the Xcode and Metal toolchain used for installation. |
| Tool policy changes are not applied | Stop and restart the daemon with the intended `--tools-config` path. |

`READY` confirms that the daemon's API is listening. `alloyd --check-native`
checks CPU and Metal without a model. A successful chat response confirms
that the selected model can generate text.

## Upgrade

```bash
brew update
brew upgrade Metallurgy-io/alloy/alloy
```

Stop the old foreground daemon, then run `alloy` again. Settings, models,
sessions and cache data are kept outside Homebrew's Cellar. A compatible
running daemon is reused until you stop it.
