// MSH1: little-endian magic and three uint32 element counts, followed by
// float32 xyz positions, uint32 triangle indices and optional packed face colors.
export function decodeMesh(data) {
  if (data.byteLength < 16) throw Error('Truncated mesh header');
  const [magic, v, t, c] = new Uint32Array(data, 0, 4);
  if (magic !== 0x3148534d || !v || v % 3 || !t || t % 3 ||
      (c && c !== t / 3) || data.byteLength !== 16 + 4 * (v + t + c)) {
    throw Error('Invalid mesh layout');
  }
  return {
    vtx: new Float32Array(data, 16, v),
    tris: new Uint32Array(data, 16 + 4 * v, t),
    colors: new Uint32Array(data, 16 + 4 * (v + t), c),
  };
}

async function fetchMesh(url, signal) {
  const response = await fetch(url, { signal });
  if (!response.ok) throw Error(`${url}: HTTP ${response.status}`);
  return decodeMesh(await response.arrayBuffer());
}

// A superseded request resolves to undefined even if its fetch already finished.
export function meshLoader(fetchData = fetchMesh) {
  let current;
  return async url => {
    current?.abort();
    current = new AbortController();
    const { signal } = current;
    try {
      const result = await fetchData(url, signal);
      if (!signal.aborted) return result;
    } catch (error) {
      if (!signal.aborted) throw error;
    }
  };
}
