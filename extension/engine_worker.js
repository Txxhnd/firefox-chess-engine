// Web Worker running the custom Rust WebAssembly chess engine

let wasmExports = null;
let initPromise = null;

async function ensureWasmLoaded(wasmUrl) {
  if (wasmExports) return wasmExports;
  if (initPromise) return initPromise;

  initPromise = (async () => {
    const response = await fetch(wasmUrl);
    const bytes = await response.arrayBuffer();
    const { instance } = await WebAssembly.instantiate(bytes, {});
    wasmExports = instance.exports;
    wasmExports.engine_init();
    return wasmExports;
  })();

  return initPromise;
}

function runWasmSearch(exports, fen, depth, hashMb, maxDepthCap) {
  if (typeof exports.set_hash_mb === "function" && hashMb) {
    exports.set_hash_mb(Number(hashMb));
  }
  if (typeof exports.set_depth_cap === "function" && maxDepthCap !== undefined) {
    exports.set_depth_cap(Number(maxDepthCap) || 0);
  }

  const encoder = new TextEncoder();
  const decoder = new TextDecoder();
  const fenBytes = encoder.encode(fen);

  const ptr = exports.alloc_buf(fenBytes.length);
  const memIn = new Uint8Array(exports.memory.buffer, ptr, fenBytes.length);
  memIn.set(fenBytes);

  const t0 = performance.now();
  const resPtr = exports.search_fen(ptr, fenBytes.length, depth);
  const elapsedMs = Math.round(performance.now() - t0);

  const resLen = exports.get_result_len();
  const resBytes = new Uint8Array(exports.memory.buffer, resPtr, resLen);
  const jsonStr = decoder.decode(resBytes);

  exports.free_buf(ptr, fenBytes.length);

  const parsed = JSON.parse(jsonStr);
  parsed.elapsedMs = elapsedMs;
  parsed.fen = fen;
  parsed.wasmMemMb = Number((exports.memory.buffer.byteLength / (1024 * 1024)).toFixed(1));
  return parsed;
}

self.onmessage = async (event) => {
  const { id, type, wasmUrl, fen, depth, hashMb, maxDepthCap } = event.data;

  if (type === "INIT") {
    try {
      await ensureWasmLoaded(wasmUrl);
      self.postMessage({ id, type: "INIT_OK" });
    } catch (err) {
      self.postMessage({ id, type: "ERROR", error: String(err) });
    }
    return;
  }

  if (type === "SEARCH") {
    try {
      const exports = await ensureWasmLoaded(wasmUrl);
      const result = runWasmSearch(exports, fen, depth || 6, hashMb || 8, maxDepthCap || 0);
      self.postMessage({ id, type: "SEARCH_RESULT", result });
    } catch (err) {
      self.postMessage({ id, type: "ERROR", error: String(err) });
    }
  }
};
