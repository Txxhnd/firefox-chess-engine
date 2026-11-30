// Background script managing the Web Worker & bridging content scripts / popup

const extApi = typeof browser !== "undefined" ? browser : chrome;
const wasmUrl = extApi.runtime.getURL("wasm/chess_engine.wasm");

let worker = null;
let reqCounter = 0;
const pendingRequests = new Map();

function getWorker() {
  if (!worker) {
    worker = new Worker(extApi.runtime.getURL("engine_worker.js"));
    worker.onmessage = (event) => {
      const { id, type, result, error } = event.data;
      const resolver = pendingRequests.get(id);
      if (resolver) {
        pendingRequests.delete(id);
        if (type === "ERROR") {
          resolver.reject(new Error(error));
        } else {
          resolver.resolve(result || { ok: true });
        }
      }
    };
    worker.postMessage({ id: 0, type: "INIT", wasmUrl });
  }
  return worker;
}

function searchFenInWorker(fen, depth, hashMb, maxDepthCap) {
  return new Promise((resolve, reject) => {
    const id = ++reqCounter;
    pendingRequests.set(id, { resolve, reject });
    getWorker().postMessage({
      id,
      type: "SEARCH",
      wasmUrl,
      fen,
      depth: Number(depth) || 6,
      hashMb: Number(hashMb) || 8,
      maxDepthCap: Number(maxDepthCap) || 0
    });
  });
}

// Initialize worker on startup
getWorker();

extApi.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (!message || !message.action) return false;

  if (message.action === "ANALYZE_FEN") {
    searchFenInWorker(message.fen, message.depth, message.hashMb, message.maxDepthCap)
      .then((result) => sendResponse({ ok: true, result }))
      .catch((err) => sendResponse({ ok: false, error: err.message }));
    return true; // keep channel open for async sendResponse
  }

  return false;
});
