import { test } from 'node:test'
import assert from 'node:assert/strict'
import { apply, gpuDevicePaths, withGpu } from '../index.js'

const DEVICES = ['/dev/dri', '/dev/nvidia0', '/dev/nvidiactl']

test('gpuDevicePaths keeps dri, kfd and nvidia nodes only', () => {
  const listing = ['null', 'dri', 'nvidia0', 'nvidiactl', 'nvidia-uvm', 'nvidia-caps', 'kfd', 'tty0', 'shm']
  assert.deepEqual(gpuDevicePaths(listing), [
    '/dev/dri', '/dev/kfd', '/dev/nvidia-caps', '/dev/nvidia-uvm', '/dev/nvidia0', '/dev/nvidiactl',
  ])
})

test('withGpu binds devices after --dev /dev and before the bwrap separator', () => {
  const argv = ['bwrap', '--ro-bind', '/', '/', '--dev', '/dev', '--tmpfs', '/tmp', '--', 'bash', '-c', 'glxinfo -- x']
  assert.deepEqual(withGpu(argv, DEVICES), [
    'bwrap', '--ro-bind', '/', '/', '--dev', '/dev', '--tmpfs', '/tmp',
    '--dev-bind-try', '/dev/dri', '/dev/dri',
    '--dev-bind-try', '/dev/nvidia0', '/dev/nvidia0',
    '--dev-bind-try', '/dev/nvidiactl', '/dev/nvidiactl',
    '--', 'bash', '-c', 'glxinfo -- x',
  ])
})

test('withGpu detects a custom bwrap runner path by its --dev mount', () => {
  const argv = ['/opt/bin/my-bwrap', '--dev', '/dev', '--', 'true']
  assert.deepEqual(withGpu(argv, ['/dev/dri']), ['/opt/bin/my-bwrap', '--dev', '/dev', '--dev-bind-try', '/dev/dri', '/dev/dri', '--', 'true'])
})

test('withGpu grants read-write device access under landlock', () => {
  const argv = ['/x/landlock-run', '--ro', '/', '--rw', '/dev/null', '--', 'bash', '-c', 'true']
  assert.deepEqual(withGpu(argv, ['/dev/dri', '/dev/nvidia0']), [
    '/x/landlock-run', '--ro', '/', '--rw', '/dev/null', '--rw', '/dev/dri', '--rw', '/dev/nvidia0', '--', 'bash', '-c', 'true',
  ])
})

test('withGpu leaves unknown runners and empty device lists alone', () => {
  const seatbelt = ['sandbox-exec', '-p', '(version 1)', '--', 'true']
  assert.deepEqual(withGpu(seatbelt, DEVICES), seatbelt)
  const bwrap = ['bwrap', '--dev', '/dev', '--', 'true']
  assert.deepEqual(withGpu(bwrap, []), bwrap)
})

function fakeContext() {
  const confined = []
  const sandbox = {
    async confine(argv, policy) {
      confined.push(policy)
      return { argv: ['bwrap', '--dev', '/dev', '--', ...argv], enforcement: 'full', denialSignatures: [], runnerFailureRules: [] }
    },
  }
  const tools = new Map()
  const cleanups = []
  const ctx = {
    sandbox,
    tools: { register: (def) => { tools.set(def.name, def); return () => tools.delete(def.name) } },
    effect(setup) { cleanups.push(setup()) },
    dispose() { for (const fn of cleanups.splice(0).reverse()) fn() },
  }
  return { ctx, tools, confined }
}

const exec = (id) => ({ agent: { session: { id } } })
const policy = (sessionId) => ({ mode: 'workspace-write', workspaceRoot: '/w', sessionId })

test('sessions get GPU binds only after gpu_request, and lose them after gpu_release', async () => {
  const { ctx, tools } = fakeContext()
  apply(ctx, { devices: ['/dev/dri'] })
  const run = async (id) => (await ctx.sandbox.confine(['bash', '-c', 'true'], policy(id))).argv

  assert.ok(!(await run('s1')).includes('--dev-bind-try'))
  const granted = await tools.get('gpu_request').execute({}, exec('s1'))
  assert.match(granted, /\/dev\/dri/)
  assert.ok((await run('s1')).includes('--dev-bind-try'))
  assert.ok(!(await run('s2')).includes('--dev-bind-try'), 'other sessions stay without GPU')
  assert.ok(!(await run(undefined)).includes('--dev-bind-try'), 'agentless calls stay without GPU')

  await tools.get('gpu_release').execute({}, exec('s1'))
  assert.ok(!(await run('s1')).includes('--dev-bind-try'))
})

test('gpu_request refuses calls without an agent session', async () => {
  const { ctx, tools } = fakeContext()
  apply(ctx, { devices: ['/dev/dri'] })
  await assert.rejects(tools.get('gpu_request').execute({}, {}), /session/)
})

test('gpu_request reports when the host exposes no GPU nodes', async () => {
  const { ctx, tools } = fakeContext()
  apply(ctx, { devices: [] })
  assert.match(await tools.get('gpu_request').execute({}, exec('s1')), /no GPU device/i)
})

test('tool definitions carry the registry contract', () => {
  const { ctx, tools } = fakeContext()
  apply(ctx, { devices: [] })
  for (const name of ['gpu_request', 'gpu_release']) {
    const def = tools.get(name)
    assert.deepEqual(def.parameters, { type: 'object', properties: {} })
    assert.deepEqual(def.output.schema, { type: 'string' })
    assert.deepEqual(def.output.render({}, 'ok'), [{ type: 'text', text: 'ok' }])
  }
})

test('dispose restores the original confine', async () => {
  const { ctx } = fakeContext()
  const original = ctx.sandbox.confine
  apply(ctx, { devices: ['/dev/dri'] })
  assert.notEqual(ctx.sandbox.confine, original)
  ctx.dispose()
  assert.equal(ctx.sandbox.confine, original)
})

test('bash failures mentioning missing GPU devices hint gpu_request until granted', async () => {
  const listeners = []
  const { ctx, tools } = fakeContext()
  ctx.on = (event, fn) => {
    listeners.push({ event, fn })
    return () => {
      const idx = listeners.findIndex(item => item.fn === fn)
      if (idx >= 0) listeners.splice(idx, 1)
    }
  }
  apply(ctx, { devices: ['/dev/dri'] })
  const hook = listeners.find(item => item.event === 'tools/post-execute')?.fn
  assert.equal(typeof hook, 'function')

  const gpuError = {
    isError: true,
    content: [{ type: 'text', text: 'Error: GLXBadFBConfig (failed to create context)' }],
  }
  const accept = async () => ({ kind: 'accept' })

  const hinted = await hook({ name: 'bash', agent: { session: { id: 's1' } } }, gpuError, accept)
  assert.equal(hinted.kind, 'accept')
  assert.match(hinted.content.at(-1).text, /gpu_request/)

  const unrelated = await hook(
    { name: 'bash', agent: { session: { id: 's1' } } },
    { isError: true, content: [{ type: 'text', text: 'command not found: foo' }] },
    accept,
  )
  assert.deepEqual(unrelated, { kind: 'accept' })

  const nonBash = await hook({ name: 'read_file', agent: { session: { id: 's1' } } }, gpuError, accept)
  assert.deepEqual(nonBash, { kind: 'accept' })

  await tools.get('gpu_request').execute({}, exec('s1'))
  const afterGrant = await hook({ name: 'bash', agent: { session: { id: 's1' } } }, gpuError, accept)
  assert.deepEqual(afterGrant, { kind: 'accept' }, 'no hint once session already holds a GPU grant')
})
