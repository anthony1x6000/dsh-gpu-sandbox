/**
 * On-demand GPU access for sandboxed DSH bash calls.
 *
 * The Linux bwrap profile mounts a fresh `--dev /dev`, which hides
 * `/dev/dri` and `/dev/nvidia*`, so GL/Vulkan/CUDA fail inside the sandbox.
 * Nothing changes by default. An agent calls `gpu_request`; from then on every
 * confined command of that session gets the host GPU nodes bound back in
 * (`--dev-bind-try` under bwrap, `--rw` grants under Landlock). `gpu_release`
 * drops them. Grants live in memory and end with the DSH process.
 *
 * @module dsh-gpu-sandbox
 */
import { readdirSync } from 'node:fs'
import { basename } from 'node:path'

export const name = 'gpu-sandbox'
export const inject = ['sandbox', 'tools']

const GPU_NODE = /^(dri|kfd|nvidia.*)$/

const GPU_FAILURE_RE = /GLXBadFBConfig|\/dev\/dri|no CUDA-capable device|CUDA.{0,24}unavailable|failed to create.{0,24}context|llvmpipe|No OpenGL|VK_ERROR_INITIALIZATION_FAILED|ERROR_INCOMPATIBLE_DRIVER/i

function resultText(result) {
  const parts = []
  if (typeof result?.error?.message === 'string') parts.push(result.error.message)
  if (Array.isArray(result?.content)) {
    for (const part of result.content) {
      if (typeof part?.text === 'string') parts.push(part.text)
    }
  }
  return parts.join('\n')
}

/**
 * Host GPU device nodes worth exposing.
 * @param {string[]} [entries] - `/dev` listing; read live when omitted.
 * @returns {string[]} sorted absolute paths.
 */
export function gpuDevicePaths(entries = readdirSync('/dev')) {
  return entries.filter(entry => GPU_NODE.test(entry)).sort().map(entry => `/dev/${entry}`)
}

/**
 * Add GPU device access to a confined argv, right before the runner's `--`.
 * Unknown runners (Seatbelt, Windows ACL) come back unchanged.
 * @param {string[]} argv - `ConfinedArgv.argv` from the sandbox provider.
 * @param {string[]} devices - absolute device paths.
 * @returns {string[]}
 */
export function withGpu(argv, devices) {
  const separator = argv.indexOf('--')
  if (separator < 0 || devices.length === 0) return argv
  const profile = argv.slice(1, separator)
  let grants
  if (basename(argv[0]) === 'bwrap' || profile.includes('--dev')) {
    grants = devices.flatMap(device => ['--dev-bind-try', device, device])
  } else if (basename(argv[0]).startsWith('landlock-run') || profile.includes('--ro')) {
    grants = devices.flatMap(device => ['--rw', device])
  } else {
    return argv
  }
  return [...argv.slice(0, separator), ...grants, ...argv.slice(separator)]
}

/** Replace `target[key]`, returning a disposer that restores the exact prior state. */
function patchMethod(target, key, replacement) {
  const own = Object.getOwnPropertyDescriptor(target, key)
  Object.defineProperty(target, key, { value: replacement, writable: true, configurable: true })
  return () => {
    if (own) Object.defineProperty(target, key, own)
    else delete target[key]
  }
}

function textTool(name, description, run) {
  return {
    name,
    description,
    parameters: { type: 'object', properties: {} },
    output: { schema: { type: 'string' }, render: (_args, value) => [{ type: 'text', text: value }] },
    isConcurrencySafe: () => true,
    async execute(_args, exec) {
      const sessionId = exec?.agent?.session?.id
      if (sessionId === undefined) throw new Error(`${name} needs a calling agent session`)
      return run(sessionId)
    },
  }
}

/**
 * @param {import('@deepseek-ai/cordis').Context} ctx
 * @param {{ devices?: string[] }} [config] - `devices` pins the node list instead of scanning `/dev`.
 */
export function apply(ctx, config = {}) {
  const granted = new Set()
  const devices = () => config.devices ?? gpuDevicePaths()
  const sandbox = ctx.sandbox
  const confine = sandbox.confine

  ctx.effect(() => patchMethod(sandbox, 'confine', async function (argv, policy, signal) {
    const confined = await confine.call(this, argv, policy, signal)
    if (policy?.sessionId === undefined || !granted.has(policy.sessionId)) return confined
    return { ...confined, argv: withGpu(confined.argv, devices()) }
  }))

  ctx.tools.register(textTool(
    'gpu_request',
    'Expose the host GPU (/dev/dri, /dev/nvidia*, /dev/kfd) to this session\'s sandboxed bash calls. '
      + 'The bash sandbox hides GPU devices by default, so OpenGL/GLX/EGL/Vulkan/CUDA programs fail '
      + '(e.g. "GLXBadFBConfig", "failed to create context", software llvmpipe renderer, no /dev/dri). '
      + 'Call this once before launching games, GPU builds, or rendering; it is granted immediately, '
      + 'no approval needed. Applies to later bash calls in this session only.',
    (sessionId) => {
      const nodes = devices()
      if (nodes.length === 0) return 'No GPU device nodes found under /dev on this host; nothing to expose.'
      granted.add(sessionId)
      return `GPU granted for this session. Later sandboxed bash calls see: ${nodes.join(', ')}. `
        + 'Unconfined (danger-full-access) calls already see them. Release with gpu_release.'
    },
  ))

  ctx.tools.register(textTool(
    'gpu_release',
    'Hide the host GPU again from this session\'s sandboxed bash calls (undoes gpu_request).',
    (sessionId) => granted.delete(sessionId)
      ? 'GPU released; later sandboxed bash calls no longer see GPU devices.'
      : 'This session had no GPU grant.',
  ))

  if (typeof ctx.on === 'function') {
    const disposeHint = ctx.on('tools/post-execute', async (exec, result, next) => {
      const decision = await next()
      if (decision?.kind !== 'accept' || result?.isError !== true) return decision
      if (exec?.name !== 'bash') return decision
      const sessionId = exec?.agent?.session?.id
      if (sessionId !== undefined && granted.has(sessionId)) return decision
      if (!GPU_FAILURE_RE.test(resultText(result))) return decision
      if (devices().length === 0) return decision
      const content = Array.isArray(decision.content)
        ? decision.content
        : Array.isArray(result?.content) ? result.content : []
      return {
        ...decision,
        content: [
          ...content,
          {
            type: 'text',
            text: 'Hint: The bash sandbox hides host GPU devices by default. Call gpu_request to expose them for this session, then retry.',
          },
        ],
      }
    })
    if (typeof disposeHint === 'function') ctx.effect(() => disposeHint)
  }
}
