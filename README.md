# Alloy

![Status: early development](https://img.shields.io/badge/status-early%20development-orange)
[![MLX](https://img.shields.io/badge/inference-MLX-blue)](https://github.com/ml-explore/mlx)
[![Rust](https://img.shields.io/badge/core-Rust-DEA584?logo=rust)](https://www.rust-lang.org/)
[![Apple Silicon](https://img.shields.io/badge/platform-Apple%20Silicon-black?logo=apple)](https://github.com/ml-explore/mlx)
[![Apache 2.0 license](https://img.shields.io/badge/license-Apache%202.0-blue)](LICENSE)

Alloy runs AI agents locally on Apple Silicon, with MLX handling inference and
a single Rust daemon managing conversations and tools. It's built for sessions
that outlast a quick chat: it tracks memory use, adjusts work when memory gets
tight, and summarizes older conversation history into checkpoints it verifies
before using. The original history stays saved, and compatible KV cache can
be kept in RAM or on SSD and reused after a restart. You use it from the
terminal to chat, approve tool calls, and see what the model and your Mac are
doing.

**Early development.** Model availability depends on the profile and its
qualification; see [model support](docs/architecture.md#model-support).
The Homebrew tap pins a preview revision; current-source features can differ.

## Models

Native text implementations are already in the codebase for **Qwen3 text and
Coder, Llama 3, Gemma 3 and 4, Ornith, Qwen3.5, Phi, SmolLM3 and Ministral 3**.
They share the daemon's agent, tool and cache pipeline. Availability depends on
the profile's qualification; see [model support](docs/architecture.md#model-support).

The [development plan](docs/architecture.md#model-roadmap) also includes:

| Use | Models | Plan |
| --- | --- | --- |
| Vision and OCR | Qwen2.5-VL, 3B/7B class | Phase 7 |
| Speech recognition | Whisper large-v3-turbo | Phase 7 |
| Speech generation | Kokoro-82M, bf16/8-bit/4-bit | Phase 7 |
| Draft decoding | Qwen3-0.6B paired with Qwen3-4B | Phase 5 |
| Embeddings and reranking | No specific models named in FR-10 | Phase 7, if time permits |

The plan also includes an optional oMLX backend and a checkpoint conversion
tool. See the [full model roadmap](docs/architecture.md#model-roadmap) for the
14 text profiles, larger model capacity targets and optional extensions.

## Install

Requires Apple Silicon, macOS 14+, Homebrew, and Xcode 15+ with Metal tools.
The first installation builds from source.

```bash
brew tap --custom-remote metallurgy-io/alloy https://github.com/Metallurgy-io/alloy.git
brew trust --formula metallurgy-io/alloy/alloy
brew install Metallurgy-io/alloy/alloy
```

## Start

```bash
alloy
```

Choose an existing model or explicitly download one on first use. Chat opens
at the `You  ›` prompt in the same terminal. Ctrl+D exits and stops the daemon
this session started. An existing daemon stays running.

Run `alloy monitor` in another terminal to view system and model activity.

Ctrl+C stops the daemon started by that terminal. Use `alloy doctor` for setup
or connection problems. See [Getting started](docs/getting-started.md) for
model setup, saved sessions and upgrades.

## Documentation

- [Getting started](docs/getting-started.md)
- [Tools and approvals](docs/tools/configuration.md) — current source builds
- [System monitor](docs/monitor.md)
- [Runtime architecture and model support](docs/architecture.md)
- [Local API](docs/api.md)
- [All documentation](docs/README.md)

## Contributor checkout

See [Contributor setup](docs/contributing.md) for build dependencies, source
launch commands and development conventions.

### Local pre-push checks

The hook runs local verification without starting a GitHub Actions runner. The
old personal-host runner is retired; trusted main CI uses protected supervision
and disposable macOS VMs. See [pre-push setup](docs/contributing.md#local-pre-push-checks)
for local prerequisites and the [runner isolation policy](docs/security/persistent-macos-runner-policy.md)
for CI admission and cleanup requirements.

## License and security

[Apache 2.0](LICENSE). Report vulnerabilities through [SECURITY.md](SECURITY.md).
