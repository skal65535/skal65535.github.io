import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { runInNewContext } from 'node:vm';

const read = path => readFileSync(new URL('../' + path, import.meta.url), 'utf8');

test('numeric arguments reject malformed values and clamp valid ones', () => {
  const scope = { location: { search: '?a=oops&b=Infinity&c=3px&d=&e=1e-2&f=-2&g=7&h=.5' }, URLSearchParams };
  runInNewContext(read('common/args.js'), scope);
  for (const key of 'abcd') assert.equal(scope.parse_arg(key, 1, 0, 3), 1);
  assert.equal(scope.parse_arg('e', 1), .01);
  assert.equal(scope.parse_arg_int('f', 1, 0, 3), 0);
  assert.equal(scope.parse_arg_int('g', 1, 0, 3), 3);
  assert.equal(scope.parse_arg_int('h', 1, 0, 3), 1);
});

test('SNL recovers a noiseless triangle from perturbed coordinates', async () => {
  const { simulateMeasurements, recoverGeometry, alignPoints, triangulate } =
    await import('../SNL/geometry.js');
  const points = [{x: 0, y: 0}, {x: 30, y: 0}, {x: 0, y: 40}];
  const distances = simulateMeasurements(points, 3, 0, 1);
  assert.equal(distances[1][2], 50);
  const start = [{x: 2, y: 1}, ...points.slice(1)];
  const result = recoverGeometry(3, distances, 100, 100, start, 1);
  assert.ok(alignPoints(points, result).error < 1e-5);
  assert.equal(triangulate(points).length, 3);
});

test('mesh loads ignore stale results and propagate current failures', async () => {
  const { meshLoader } = await import('../common/mesh.js');
  const pending = [];
  const load = meshLoader((url, signal) => new Promise(resolve => pending.push({signal, resolve})));
  const first = load('old');
  const second = load('new');
  assert.ok(pending[0].signal.aborted);
  pending[1].resolve(2);
  assert.equal(await second, 2);
  pending[0].resolve(1);
  assert.equal(await first, undefined);
  const fail = meshLoader(async () => { throw Error('network'); });
  await assert.rejects(fail('bad'), /network/);
  await assert.rejects(meshLoader()('data:application/octet-stream,short'), /mesh/i);
});

test('decode both mesh formats and reject invalid layouts', async () => {
  const { decodeMesh } = await import('../common/mesh.js');
  for (const dir of ['BVH', 'trisoup']) {
    const page = read(dir + '/index.html');
    const paths = [...page.matchAll(/'\.\/([\w]+\.bin)'/g)];
    assert.equal(paths.length, dir === 'BVH' ? 6 : 2);
    for (const [, file] of paths) {
      const bytes = readFileSync(new URL('../' + dir + '/' + file, import.meta.url));
      const data = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length);
      const { tris, vtx, colors } = decodeMesh(data);
      assert.ok(tris.every(i => i < vtx.length / 3));
      assert.ok(vtx.every(Number.isFinite));
      assert.equal(colors.length, dir === 'BVH' ? 0 : tris.length / 3);
      new Uint32Array(data)[1] += 3;
      assert.throws(() => decodeMesh(data), /mesh/i);
    }
  }
});

test('failed pipeline setup releases new buffers and preserves the active mesh', async () => {
  const { uploadMesh } = await import('../common/mesh_viewer.js');
  const gpu = { tris: buffer(), vtx: buffer(), colors: buffer() };
  const released = [];
  function buffer() {
    return {
      getMappedRange: () => new ArrayBuffer(16), unmap() {},
      destroy() { released.push(this); },
    };
  }
  const render = { GPU: gpu, device: { createBuffer: buffer } };
  const data = { vtx: new Float32Array(3), tris: new Uint32Array(3), colors: new Uint32Array(1) };
  const previous = globalThis.GPUBufferUsage;
  globalThis.GPUBufferUsage = { INDEX: 1, VERTEX: 2, STORAGE: 4, COPY_DST: 8 };
  try {
    assert.throws(() => uploadMesh(render, data, null, () => { throw Error('pipeline'); }), /pipeline/);
    assert.equal(render.GPU, gpu);
    assert.equal(released.length, 3);
    assert.ok(Object.values(gpu).every(b => !released.includes(b)));
    uploadMesh(render, data, null, () => {});
    assert.deepEqual(released.slice(3), Object.values(gpu));
    assert.ok(Object.values(render.GPU).every(b => !released.includes(b)));
  } finally {
    globalThis.GPUBufferUsage = previous;
  }
});
