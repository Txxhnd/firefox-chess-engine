const extApi = typeof browser !== "undefined" ? browser : chrome;

const toggleEnabled = document.getElementById("toggleEnabled");
const toggleArrow = document.getElementById("toggleArrow");
const depthSlider = document.getElementById("depthSlider");
const depthVal = document.getElementById("depthVal");
const depthCapSelect = document.getElementById("depthCapSelect");
const hashMbSelect = document.getElementById("hashMbSelect");
const fenInput = document.getElementById("fenInput");
const analyzeBtn = document.getElementById("analyzeBtn");
const sandboxResult = document.getElementById("sandboxResult");
const presetBtns = document.querySelectorAll(".preset-btn");

const ELO_LABELS = {
  1: "1 (~1000 Elo)",
  2: "2 (~1850 Elo)",
  3: "3 (~2050 Elo)",
  4: "4 (~2250 CM)",
  5: "5 (~2450 IM)",
  6: "6 (~2600 GM)",
  7: "7 (~2680 GM)",
  8: "8 (~2740 SGM)",
  9: "9 (~2800 Max)",
  10: "10 (🔥 Aggressive)"
};

function formatLevel(d) {
  return ELO_LABELS[d] || String(d);
}

function formatNps(nodes, elapsedMs) {
  if (!nodes || !elapsedMs || elapsedMs <= 0) return "-";
  const nps = Math.round((nodes * 1000) / elapsedMs);
  if (nps >= 1_000_000) return `${(nps / 1_000_000).toFixed(2)}M/s`;
  if (nps >= 1_000) return `${Math.round(nps / 1_000)}k/s`;
  return `${nps}/s`;
}

function updateLevelStyling(d) {
  const isAgg = Number(d) === 10;
  depthVal.textContent = formatLevel(d);
  depthVal.classList.toggle("aggressive", isAgg);
  depthSlider.classList.toggle("aggressive", isAgg);
}

function loadSettings() {
  extApi.storage.local.get(
    { enabled: true, showArrow: true, depth: 6, hashMb: 8, maxDepthCap: 0 },
    (items) => {
      toggleEnabled.checked = items.enabled;
      toggleArrow.checked = items.showArrow;
      depthSlider.value = items.depth;
      depthCapSelect.value = String(items.maxDepthCap || 0);
      hashMbSelect.value = String(items.hashMb || 8);
      updateLevelStyling(items.depth);
    }
  );
}

function saveSettings() {
  const settings = {
    enabled: toggleEnabled.checked,
    showArrow: toggleArrow.checked,
    depth: Number(depthSlider.value),
    hashMb: Number(hashMbSelect.value) || 8,
    maxDepthCap: Number(depthCapSelect.value) || 0
  };
  updateLevelStyling(settings.depth);
  extApi.storage.local.set(settings);

  // Notify active tab content script
  extApi.tabs.query({ active: true, currentWindow: true }, (tabs) => {
    if (tabs[0] && tabs[0].id) {
      extApi.tabs.sendMessage(tabs[0].id, {
        action: "SETTINGS_UPDATED",
        settings
      }).catch(() => {});
    }
  });
}

toggleEnabled.addEventListener("change", saveSettings);
toggleArrow.addEventListener("change", saveSettings);
depthSlider.addEventListener("input", saveSettings);
depthCapSelect.addEventListener("change", saveSettings);
hashMbSelect.addEventListener("change", saveSettings);

presetBtns.forEach((btn) => {
  btn.addEventListener("click", () => {
    fenInput.value = btn.getAttribute("data-fen");
    analyzeBtn.click();
  });
});

analyzeBtn.addEventListener("click", () => {
  const fen = fenInput.value.trim();
  const depth = Number(depthSlider.value) || 6;
  const hashMb = Number(hashMbSelect.value) || 8;
  const maxDepthCap = Number(depthCapSelect.value) || 0;
  sandboxResult.textContent = "Searching in v8 Hybrid NNUE Wasm worker...";

  extApi.runtime.sendMessage(
    { action: "ANALYZE_FEN", fen, depth, hashMb, maxDepthCap },
    (response) => {
      if (!response || !response.ok) {
        sandboxResult.textContent = "Error: " + (response ? response.error : "No response");
        return;
      }
      const r = response.result;
      if (r.error) {
        sandboxResult.textContent = "Error: " + r.error;
        return;
      }
      const evalText = r.isMate
        ? `Mate in ${Math.abs(r.mateIn)} (${r.whiteScoreCp > 0 ? "White" : "Black"})`
        : `${r.whiteScoreCp >= 0 ? "+" : ""}${(r.whiteScoreCp / 100).toFixed(2)}`;
      const isBook = r.nodes <= 1 && r.pv && r.pv.includes("Book");
      const speedText = isBook ? "BOOK" : formatNps(r.nodes, r.elapsedMs);
      const depthStr = isBook ? "Book" : `${r.depth}/${r.seldepth || r.depth}`;
      const memStr = r.wasmMemMb ? `${r.wasmMemMb}MB (TT ${r.ttFillPct ?? 0}%)` : `${r.hashMb || hashMb}MB`;

      sandboxResult.innerHTML =
        `Best: <span class="highlight">${r.bestMove}</span> &nbsp;|&nbsp; Eval: <span class="highlight-cyan">${evalText}</span><br>` +
        `Depth: ${depthStr} &nbsp;|&nbsp; Speed: ${speedText} &nbsp;|&nbsp; ${r.elapsedMs}ms<br>` +
        `RAM: ${memStr} &nbsp;|&nbsp; Nodes: ${r.nodes.toLocaleString()}<br>` +
        `PV: ${r.pv || r.bestMove}`;
    }
  );
});

loadSettings();
