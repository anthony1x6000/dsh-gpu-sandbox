dsh plugin add "github:anthony1x6000/dsh-gpu-sandbox#main"

# dsh-gpu-sandbox

On-demand GPU access for sandboxed [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness) bash calls.

## Problem

On Linux the DSH bash sandbox (`@deepseek-ai/dsh-sandbox-local`, bwrap runner) mounts a fresh
`--dev /dev`, so `/dev/dri`, `/dev/nvidia*` and `/dev/kfd` are missing inside confined
commands. OpenGL/GLX/EGL/Vulkan/CUDA then fail, e.g. Minecraft dies with
`GLX: Failed to create context: GLXBadFBConfig`.

## What it does

GPU stays hidden by default. An agent that needs it calls one tool:

| Tool | Effect |
|---|---|
| `gpu_request` | Grants the GPU to the calling session immediately, with no approval prompt. Later confined bash calls of that session get the host GPU nodes |
| `gpu_release` | Hides them again for that session |

The plugin wraps `ctx.sandbox.confine` and, for granted sessions only, inserts device access
right before the runner's `--` separator:

- bwrap: `--dev-bind-try <node> <node>` after `--dev /dev`
- Landlock: `--rw <node>` (Landlock ABI 5+ also grants device ioctls)
- Seatbelt / Windows: unchanged (they don't hide devices)

Nodes are scanned from `/dev` on every call (`dri`, `kfd`, `nvidia*`). Pin them instead with row config:

```yaml
- id: gpu-sandbox
  name: 'dsh-gpu-sandbox'
  config:
    devices: [/dev/dri]
```

## Limits

- Grants are per session (subagents request their own) and are kept in memory, so they end when DSH restarts.
- `danger-full-access` calls are unconfined and already see the GPU, so the grant changes nothing for them.
- This exposes device nodes only. A display server socket must still be reachable: X11 works through
  the abstract socket, and Wayland sockets under `$XDG_RUNTIME_DIR` stay visible through the read-only root bind.

## Develop

`npm test` (CI runs it on Node 22/24 plus a real bwrap end-to-end check).
