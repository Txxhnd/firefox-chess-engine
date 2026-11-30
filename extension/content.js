// Content script for Lichess.org and Chess.com board detection, Wasm analysis, and SVG overlay

(() => {
  if (window.__rustWasmChessInjected) return;
  window.__rustWasmChessInjected = true;

  const extApi = typeof browser !== "undefined" ? browser : chrome;

  let settings = {
    enabled: true,
    showArrow: true,
    depth: 6,
    hashMb: 8,
    maxDepthCap: 0,
    sideMode: "auto" // "auto", "w", "b"
  };

  let lastPlacementKey = "";
  let prevGrid = null;
  let inferredSideToMove = "w";
  let epSquare = "-";
  const lostCastling = new Set(); // rights whose king/rook has left home since the last reset
  const START_PLACEMENT = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR";
  let lastAnalyzedFen = "";
  let lastResult = null;
  let debounceTimer = null;

  // ==========================================================================
  // 1. UI HUD CREATION & DRAGGING
  // ==========================================================================

  let hudEl = null;
  let isCollapsed = false;

  function formatNps(nodes, elapsedMs) {
    if (!nodes || !elapsedMs || elapsedMs <= 0) return "-";
    const nps = Math.round((nodes * 1000) / elapsedMs);
    if (nps >= 1_000_000) return `${(nps / 1_000_000).toFixed(2)}M/s`;
    if (nps >= 1_000) return `${Math.round(nps / 1_000)}k/s`;
    return `${nps}/s`;
  }

  function syncAggressiveTheme() {
    if (!hudEl) return;
    const isAgg = Number(settings.depth) === 10;
    hudEl.classList.toggle("rw-aggressive", isAgg);
    const pill = document.getElementById("rw-ver-pill");
    if (pill) {
      pill.textContent = isAgg ? "🔥 TAL" : "v8 NNUE";
    }
  }

  function createHud() {
    if (document.getElementById("rustwasm-chess-hud")) return;

    hudEl = document.createElement("div");
    hudEl.id = "rustwasm-chess-hud";
    if (!settings.enabled) hudEl.classList.add("rw-hidden");

    hudEl.innerHTML = `
      <div class="rw-hud-header" id="rw-drag-handle">
        <div class="rw-hud-title">
          <span class="rw-status-dot"></span>
          <span>♞ RustWasm</span>
          <span class="rw-ver-pill" id="rw-ver-pill">v8 NNUE</span>
        </div>
        <div class="rw-hud-controls">
          <button class="rw-btn-mini" id="rw-copy-fen-btn" title="Copy Current FEN">⧉</button>
          <button class="rw-btn-mini" id="rw-reanalyze-btn" title="Force Re-analyze">↻</button>
          <button class="rw-btn-mini" id="rw-collapse-btn" title="Minimize / Expand">–</button>
          <button class="rw-btn-mini" id="rw-hide-btn" title="Toggle Overlay (Alt+C)">✕</button>
        </div>
      </div>
      <div class="rw-eval-bar-wrap">
        <div class="rw-eval-bar-white" id="rw-eval-bar"></div>
      </div>
      <div class="rw-hud-body">
        <div class="rw-main-metrics">
          <div class="rw-move-wrap">
            <div class="rw-best-move" id="rw-best-move">----</div>
            <span class="rw-turn-chip rw-white" id="rw-turn">White</span>
          </div>
          <div class="rw-eval-score" id="rw-eval-score">0.00</div>
        </div>
        <div class="rw-meta-grid">
          <div class="rw-meta-item" title="Main Depth / Selective Depth">Depth <span id="rw-depth">-</span></div>
          <div class="rw-meta-item" title="Nodes per Second">Speed <span id="rw-speed">-</span></div>
          <div class="rw-meta-item" title="Wasm Linear Memory & TT Hash Usage">RAM <span id="rw-ram">-</span></div>
          <div class="rw-meta-item" title="Search Time & Nodes">Time <span id="rw-time">-</span></div>
        </div>
        <div class="rw-pv-box" id="rw-pv">Waiting for board...</div>
        <div class="rw-toolbar">
          <label>Turn
            <select class="rw-select" id="rw-side-select">
              <option value="auto">Auto</option>
              <option value="w">White</option>
              <option value="b">Black</option>
            </select>
          </label>
          <label>Lvl
            <select class="rw-select" id="rw-depth-select">
              <option value="1">1 (~1000 Elo)</option>
              <option value="2">2 (~1850 Elo)</option>
              <option value="3">3 (~2050 Elo)</option>
              <option value="4">4 (~2250 CM)</option>
              <option value="5">5 (~2450 IM)</option>
              <option value="6" selected>6 (~2600 GM)</option>
              <option value="7">7 (~2680 GM)</option>
              <option value="8">8 (~2740 SGM)</option>
              <option value="9">9 (~2800 Max)</option>
              <option value="10">10 (🔥 Aggressive)</option>
            </select>
          </label>
        </div>
      </div>
    `;

    document.body.appendChild(hudEl);
    syncAggressiveTheme();

    // Drag logic
    const handle = document.getElementById("rw-drag-handle");
    let isDragging = false;
    let startX = 0, startY = 0, origLeft = 0, origTop = 0;

    handle.addEventListener("mousedown", (e) => {
      if (e.target.tagName === "BUTTON") return;
      isDragging = true;
      const rect = hudEl.getBoundingClientRect();
      hudEl.style.right = "auto";
      hudEl.style.left = rect.left + "px";
      hudEl.style.top = rect.top + "px";
      startX = e.clientX;
      startY = e.clientY;
      origLeft = rect.left;
      origTop = rect.top;
      e.preventDefault();
    });

    window.addEventListener("mousemove", (e) => {
      if (!isDragging) return;
      const dx = e.clientX - startX;
      const dy = e.clientY - startY;
      hudEl.style.left = Math.max(0, origLeft + dx) + "px";
      hudEl.style.top = Math.max(0, origTop + dy) + "px";
    });

    window.addEventListener("mouseup", () => {
      isDragging = false;
    });

    // Controls
    const copyFenBtn = document.getElementById("rw-copy-fen-btn");
    copyFenBtn.addEventListener("click", () => {
      if (!lastAnalyzedFen) return;
      navigator.clipboard?.writeText(lastAnalyzedFen).then(() => {
        copyFenBtn.textContent = "✓";
        setTimeout(() => { copyFenBtn.textContent = "⧉"; }, 900);
      }).catch(() => {});
    });

    document.getElementById("rw-reanalyze-btn").addEventListener("click", () => {
      lastAnalyzedFen = "";
      scanAndAnalyze();
    });

    const collapseBtn = document.getElementById("rw-collapse-btn");
    collapseBtn.addEventListener("click", () => {
      isCollapsed = !isCollapsed;
      hudEl.classList.toggle("rw-collapsed", isCollapsed);
      collapseBtn.textContent = isCollapsed ? "+" : "–";
    });

    document.getElementById("rw-hide-btn").addEventListener("click", () => {
      toggleOverlay();
    });

    const sideSelect = document.getElementById("rw-side-select");
    sideSelect.addEventListener("change", () => {
      settings.sideMode = sideSelect.value;
      lastAnalyzedFen = "";
      scanAndAnalyze();
    });

    const depthSelect = document.getElementById("rw-depth-select");
    depthSelect.value = String(settings.depth);
    depthSelect.addEventListener("change", () => {
      settings.depth = Number(depthSelect.value);
      extApi.storage.local.set({ depth: settings.depth });
      syncAggressiveTheme();
      lastAnalyzedFen = "";
      scanAndAnalyze();
    });
  }

  function toggleOverlay() {
    settings.enabled = !settings.enabled;
    extApi.storage.local.set({ enabled: settings.enabled });
    applySettingsVisibility();
    if (settings.enabled) {
      lastAnalyzedFen = "";
      scanAndAnalyze();
    }
  }

  function applySettingsVisibility() {
    if (!hudEl) createHud();
    if (settings.enabled) {
      hudEl.classList.remove("rw-hidden");
    } else {
      hudEl.classList.add("rw-hidden");
    }
    const svg = document.getElementById("rustwasm-arrow-svg");
    if (svg) {
      svg.style.display = settings.enabled && settings.showArrow ? "block" : "none";
    }
  }

  // Keyboard shortcut Alt+C
  window.addEventListener("keydown", (e) => {
    if (e.altKey && (e.key === "c" || e.key === "C")) {
      toggleOverlay();
    }
  });

  // ==========================================================================
  // 2. BOARD DETECTION FOR LICHESS.ORG & CHESS.COM
  // ==========================================================================

  function findBoardElement() {
    // Lichess uses <cg-board>
    const cgBoard = document.querySelector("cg-board");
    if (cgBoard) return { type: "lichess", el: cgBoard };

    // Chess.com uses <wc-chess-board> or #board-single or .board
    const wcBoard = document.querySelector("wc-chess-board, chess-board, .board[id^='board']");
    if (wcBoard) return { type: "chesscom", el: wcBoard };

    return null;
  }

  function isBoardFlipped(boardInfo) {
    if (!boardInfo) return false;
    const { type, el } = boardInfo;
    if (type === "lichess") {
      const wrap = el.closest(".cg-wrap");
      return wrap ? wrap.classList.contains("orientation-black") : false;
    }
    if (type === "chesscom") {
      return el.classList.contains("flipped");
    }
    return false;
  }

  // Extract 8x8 grid where grid[rank][file] is 'P','n', etc. or null (rank 0 = rank 1, file 0 = a-file)
  function extractGrid(boardInfo) {
    const grid = Array.from({ length: 8 }, () => Array(8).fill(null));
    if (!boardInfo) return null;

    const { type, el } = boardInfo;
    const flipped = isBoardFlipped(boardInfo);
    const rect = el.getBoundingClientRect();
    if (rect.width < 50 || rect.height < 50) return null;

    let pieceCount = 0;

    if (type === "lichess") {
      const pieces = el.querySelectorAll("piece");
      const pieceMap = {
        pawn: "p",
        knight: "n",
        bishop: "b",
        rook: "r",
        queen: "q",
        king: "k"
      };

      pieces.forEach((p) => {
        if (p.classList.contains("ghost") || p.classList.contains("dragging")) return;
        const isWhite = p.classList.contains("white");
        const isBlack = p.classList.contains("black");
        if (!isWhite && !isBlack) return;

        let pChar = null;
        for (const [cls, ch] of Object.entries(pieceMap)) {
          if (p.classList.contains(cls)) {
            pChar = isWhite ? ch.toUpperCase() : ch;
            break;
          }
        }
        if (!pChar) return;

        // Compute square from piece bounding box relative to cg-board
        const pRect = p.getBoundingClientRect();
        const cx = pRect.left + pRect.width / 2 - rect.left;
        const cy = pRect.top + pRect.height / 2 - rect.top;

        const visualCol = Math.floor((cx / rect.width) * 8);
        const visualRow = Math.floor((cy / rect.height) * 8);

        if (visualCol >= 0 && visualCol < 8 && visualRow >= 0 && visualRow < 8) {
          const file = flipped ? 7 - visualCol : visualCol;
          const rank = flipped ? visualRow : 7 - visualRow;
          grid[rank][file] = pChar;
          pieceCount++;
        }
      });
    } else if (type === "chesscom") {
      const pieces = el.querySelectorAll(".piece");
      pieces.forEach((p) => {
        const classes = Array.from(p.classList);
        let pCode = null;
        let sqCode = null;

        for (const c of classes) {
          if (/^[wb][pnbrqk]$/.test(c)) {
            pCode = c;
          } else if (/^square-\d\d$/.test(c)) {
            sqCode = c.slice(7);
          }
        }

        if (pCode && sqCode) {
          const file = parseInt(sqCode[0], 10) - 1;
          const rank = parseInt(sqCode[1], 10) - 1;
          if (file >= 0 && file < 8 && rank >= 0 && rank < 8) {
            const ch = pCode[0] === "w" ? pCode[1].toUpperCase() : pCode[1];
            grid[rank][file] = ch;
            pieceCount++;
          }
        }
      });
    }

    return pieceCount >= 2 ? grid : null;
  }

  function gridToPlacementFen(grid) {
    const rows = [];
    for (let r = 7; r >= 0; r--) {
      let empty = 0;
      let rowStr = "";
      for (let f = 0; f < 8; f++) {
        const cell = grid[r][f];
        if (!cell) {
          empty++;
        } else {
          if (empty > 0) {
            rowStr += empty;
            empty = 0;
          }
          rowStr += cell;
        }
      }
      if (empty > 0) rowStr += empty;
      rows.push(rowStr);
    }
    return rows.join("/");
  }

  function detectTurn(grid, placement, boardInfo) {
    if (settings.sideMode === "w" || settings.sideMode === "b") {
      return settings.sideMode;
    }

    // Standard starting position is always White to move
    if (placement === START_PLACEMENT) {
      inferredSideToMove = "w";
      return "w";
    }

    // 1. Compare with previous grid to see which color just vacated a square
    if (prevGrid && placement !== lastPlacementKey) {
      let whiteMoved = false;
      let blackMoved = false;
      for (let r = 0; r < 8; r++) {
        for (let f = 0; f < 8; f++) {
          const oldP = prevGrid[r][f];
          const newP = grid[r][f];
          if (oldP && oldP !== newP) {
            if (oldP === oldP.toUpperCase()) whiteMoved = true;
            else blackMoved = true;
          }
        }
      }
      if (whiteMoved && !blackMoved) {
        inferredSideToMove = "b";
        return "b";
      }
      if (blackMoved && !whiteMoved) {
        inferredSideToMove = "w";
        return "w";
      }
    }

    // 2. Fallback: check Lichess / Chess.com last-move highlights
    for (const [rank, file] of lastMoveSquares(boardInfo)) {
      const pieceOnDest = grid[rank]?.[file];
      if (pieceOnDest) {
        inferredSideToMove = pieceOnDest === pieceOnDest.toUpperCase() ? "b" : "w";
        return inferredSideToMove;
      }
    }

    return inferredSideToMove;
  }

  // Last-move highlighted squares as [rank, file] pairs (empty if the site shows none).
  function lastMoveSquares(boardInfo) {
    const out = [];
    if (boardInfo.type === "lichess") {
      const rect = boardInfo.el.getBoundingClientRect();
      const flipped = isBoardFlipped(boardInfo);
      for (const sqEl of boardInfo.el.querySelectorAll("square.last-move")) {
        const sRect = sqEl.getBoundingClientRect();
        const col = Math.floor(((sRect.left + sRect.width / 2 - rect.left) / rect.width) * 8);
        const row = Math.floor(((sRect.top + sRect.height / 2 - rect.top) / rect.height) * 8);
        if (col >= 0 && col < 8 && row >= 0 && row < 8) {
          out.push(flipped ? [row, 7 - col] : [7 - row, col]);
        }
      }
    } else if (boardInfo.type === "chesscom") {
      for (const h of boardInfo.el.querySelectorAll(".highlight")) {
        const sqClass = Array.from(h.classList).find((c) => /^square-\d\d$/.test(c));
        if (sqClass) out.push([parseInt(sqClass[8], 10) - 1, parseInt(sqClass[7], 10) - 1]);
      }
    }
    return out;
  }

  // En-passant target ("e3") if `moved(pawn, fromRank, toRank, file)` confirms a pawn double push, else "-".
  function findEnPassant(grid, moved) {
    for (let f = 0; f < 8; f++) {
      for (const [pawn, from, mid, to] of [["P", 1, 2, 3], ["p", 6, 5, 4]]) {
        if (grid[to][f] === pawn && !grid[mid][f] && !grid[from][f] && moved(pawn, from, to, f)) {
          return "abcdefgh"[f] + (mid + 1);
        }
      }
    }
    return "-";
  }

  // [rank, file, piece] squares that must stay occupied for each right, in FEN order.
  const CASTLE_HOMES = {
    K: [[0, 4, "K"], [0, 7, "R"]],
    Q: [[0, 4, "K"], [0, 0, "R"]],
    k: [[7, 4, "k"], [7, 7, "r"]],
    q: [[7, 4, "k"], [7, 0, "r"]]
  };

  // More than 4 squares changed (castling is 4) or a piece reappeared: not one move,
  // so it is a new game, a loaded position or move-list navigation.
  function historyJumped(prev, grid) {
    let changed = 0, before = 0, after = 0;
    for (let r = 0; r < 8; r++) {
      for (let f = 0; f < 8; f++) {
        if (prev[r][f] !== grid[r][f]) changed++;
        if (prev[r][f]) before++;
        if (grid[r][f]) after++;
      }
    }
    return changed > 4 || after > before;
  }

  // A right is lost for good once its king or rook is seen off its home square,
  // so a king that walks away and back no longer counts as able to castle.
  function inferCastlingRights(grid, placement) {
    if (placement === START_PLACEMENT || !prevGrid || historyJumped(prevGrid, grid)) lostCastling.clear();
    let rights = "";
    for (const [right, homes] of Object.entries(CASTLE_HOMES)) {
      if (!homes.every(([r, f, p]) => grid[r][f] === p)) lostCastling.add(right);
      else if (!lostCastling.has(right)) rights += right;
    }
    return rights || "-";
  }

  // ==========================================================================
  // 3. BOARD ARROW SVG RENDERER
  // ==========================================================================

  function drawBestMoveArrow(boardInfo, result) {
    let svg = document.getElementById("rustwasm-arrow-svg");
    if (!boardInfo || !settings.enabled || !settings.showArrow || !result || !result.bestMove || result.bestMove === "0000") {
      if (svg) svg.innerHTML = "";
      return;
    }

    const boardEl = boardInfo.el;
    if (getComputedStyle(boardEl).position === "static") {
      boardEl.style.position = "relative";
    }

    if (!svg || svg.parentElement !== boardEl) {
      if (svg) svg.remove();
      svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
      svg.id = "rustwasm-arrow-svg";
      svg.setAttribute("viewBox", "0 0 100 100");
      boardEl.appendChild(svg);
    }

    const flipped = isBoardFlipped(boardInfo);
    const fromSq = result.fromSq;
    const toSq = result.toSq;

    const fromFile = fromSq % 8;
    const fromRank = Math.floor(fromSq / 8);
    const toFile = toSq % 8;
    const toRank = Math.floor(toSq / 8);

    const x1 = ((flipped ? 7 - fromFile : fromFile) + 0.5) * 12.5;
    const y1 = ((flipped ? fromRank : 7 - fromRank) + 0.5) * 12.5;
    const x2 = ((flipped ? 7 - toFile : toFile) + 0.5) * 12.5;
    const y2 = ((flipped ? toRank : 7 - toRank) + 0.5) * 12.5;

    // Shorten line slightly so arrowhead sits cleanly at center of target square
    const dx = x2 - x1;
    const dy = y2 - y1;
    const len = Math.hypot(dx, dy) || 1;
    const shrink = 3.2;
    const tx = x2 - (dx / len) * shrink;
    const ty = y2 - (dy / len) * shrink;

    const isAgg = Number(settings.depth) === 10;
    const strokeCol = isAgg ? "rgba(249, 115, 22, 0.90)" : "rgba(34, 197, 94, 0.88)";
    const headCol = isAgg ? "rgba(249, 115, 22, 0.95)" : "rgba(34, 197, 94, 0.94)";
    const ringCol = isAgg ? "rgba(249, 115, 22, 0.55)" : "rgba(34, 197, 94, 0.55)";

    svg.innerHTML = `
      <defs>
        <filter id="rw-arrow-shadow" x="-20%" y="-20%" width="140%" height="140%">
          <feDropShadow dx="0" dy="0.4" stdDeviation="0.6" flood-color="#000000" flood-opacity="0.45"/>
        </filter>
        <marker id="rw-arrowhead" markerWidth="4.5" markerHeight="4.5" refX="2.3" refY="2.25" orient="auto">
          <polygon points="0 0, 4.5 2.25, 0 4.5" fill="${headCol}" />
        </marker>
      </defs>
      <g filter="url(#rw-arrow-shadow)">
        <circle cx="${x1}" cy="${y1}" r="2.7" fill="${ringCol}" />
        <line
          x1="${x1}" y1="${y1}"
          x2="${tx}" y2="${ty}"
          stroke="${strokeCol}"
          stroke-width="2.45"
          stroke-linecap="round"
          marker-end="url(#rw-arrowhead)"
        />
      </g>
    `;
  }

  // ==========================================================================
  // 4. ENGINE REQUEST & HUD UPDATE
  // ==========================================================================

  function updateHudWithResult(result, boardInfo) {
    if (!hudEl) createHud();
    hudEl.classList.remove("rw-searching");

    const moveEl = document.getElementById("rw-best-move");
    const scoreEl = document.getElementById("rw-eval-score");
    const depthEl = document.getElementById("rw-depth");
    const speedEl = document.getElementById("rw-speed");
    const ramEl = document.getElementById("rw-ram");
    const timeEl = document.getElementById("rw-time");
    const turnEl = document.getElementById("rw-turn");
    const pvEl = document.getElementById("rw-pv");
    const barEl = document.getElementById("rw-eval-bar");

    if (!result || result.error) {
      moveEl.textContent = "----";
      pvEl.textContent = result?.error || "No position detected";
      return;
    }

    const isBook = result.nodes <= 1 && result.pv && result.pv.includes("Book");
    moveEl.textContent = result.bestMove;
    depthEl.textContent = isBook ? "Book" : `${result.depth}/${result.seldepth || result.depth}`;
    speedEl.textContent = isBook ? "BOOK" : formatNps(result.nodes, result.elapsedMs);
    speedEl.classList.toggle("rw-book-tag", isBook);
    const memMb = result.wasmMemMb ?? result.hashMb ?? settings.hashMb;
    const ttPct = result.ttFillPct ?? 0;
    ramEl.textContent = `${memMb}M·${ttPct}%`;
    timeEl.textContent = `${result.elapsedMs}ms`;

    const isWhiteTurn = result.side === "w";
    turnEl.textContent = isWhiteTurn ? "White" : "Black";
    turnEl.classList.toggle("rw-white", isWhiteTurn);
    turnEl.classList.toggle("rw-black", !isWhiteTurn);

    pvEl.textContent = result.pv || result.bestMove;

    const whiteCp = result.whiteScoreCp;
    scoreEl.classList.remove("rw-adv-white", "rw-adv-black", "rw-mate");
    if (result.isMate) {
      const sign = whiteCp > 0 ? "+" : "-";
      scoreEl.textContent = `${sign}M${Math.abs(result.mateIn)}`;
      scoreEl.classList.add("rw-mate");
    } else {
      const pawns = whiteCp / 100;
      scoreEl.textContent = (pawns >= 0 ? "+" : "") + pawns.toFixed(2);
      if (whiteCp >= 45) scoreEl.classList.add("rw-adv-white");
      else if (whiteCp <= -45) scoreEl.classList.add("rw-adv-black");
    }

    // Sigmoid win probability for eval bar (clamped 4%..96%)
    let pct = 50;
    if (result.isMate) {
      pct = whiteCp > 0 ? 98 : 2;
    } else {
      pct = 100 / (1 + Math.exp(-whiteCp / 280));
      pct = Math.max(4, Math.min(96, pct));
    }
    barEl.style.width = `${pct.toFixed(1)}%`;

    drawBestMoveArrow(boardInfo, result);
  }

  function scanAndAnalyze() {
    if (!settings.enabled) return;
    createHud();

    const boardInfo = findBoardElement();
    if (!boardInfo) return;
    // Lichess hides the dragged piece; wait for the drop rather than read a board with a hole in it.
    if (boardInfo.el.querySelector("piece.dragging")) return;

    const grid = extractGrid(boardInfo);
    if (!grid) return;

    const placement = gridToPlacementFen(grid);
    const turn = detectTurn(grid, placement, boardInfo);
    const castling = inferCastlingRights(grid, placement);

    // Highlights show the real last move; without them, diff against the previous board.
    const hl = lastMoveSquares(boardInfo);
    if (hl.length) {
      const lit = (r, f) => hl.some(([hr, hf]) => hr === r && hf === f);
      epSquare = findEnPassant(grid, (p, from, to, f) => lit(from, f) && lit(to, f));
    } else if (placement !== lastPlacementKey) {
      epSquare = findEnPassant(grid, (p, from, to, f) => prevGrid?.[from][f] === p && prevGrid[to][f] !== p);
    }
    // A rank-3 target means White just pushed, so it is only valid with Black to move (and vice versa).
    const ep = epSquare !== "-" && (epSquare[1] === "3") === (turn === "b") ? epSquare : "-";
    const fen = `${placement} ${turn} ${castling} ${ep} 0 1`;

    prevGrid = grid;
    lastPlacementKey = placement;

    if (fen === lastAnalyzedFen && lastResult) {
      drawBestMoveArrow(boardInfo, lastResult);
      return;
    }

    lastAnalyzedFen = fen;
    if (hudEl) hudEl.classList.add("rw-searching");

    extApi.runtime.sendMessage(
      {
        action: "ANALYZE_FEN",
        fen,
        depth: settings.depth,
        hashMb: settings.hashMb,
        maxDepthCap: settings.maxDepthCap
      },
      (response) => {
        if (response && response.ok && response.result) {
          lastResult = response.result;
          updateHudWithResult(response.result, boardInfo);
        } else if (hudEl) {
          hudEl.classList.remove("rw-searching");
        }
      }
    );
  }

  function scheduleScan() {
    if (debounceTimer) clearTimeout(debounceTimer);
    debounceTimer = setTimeout(scanAndAnalyze, 120);
  }

  // ==========================================================================
  // 5. INITIALIZATION & MUTATION OBSERVER
  // ==========================================================================

  extApi.storage.local.get(
    { enabled: true, showArrow: true, depth: 6, hashMb: 8, maxDepthCap: 0 },
    (items) => {
      settings.enabled = items.enabled;
      settings.showArrow = items.showArrow;
      settings.depth = items.depth;
      settings.hashMb = items.hashMb;
      settings.maxDepthCap = items.maxDepthCap;
      createHud();
      applySettingsVisibility();
      scanAndAnalyze();
    }
  );

  extApi.runtime.onMessage.addListener((msg) => {
    if (msg && msg.action === "SETTINGS_UPDATED" && msg.settings) {
      settings.enabled = msg.settings.enabled;
      settings.showArrow = msg.settings.showArrow;
      settings.depth = msg.settings.depth;
      if (msg.settings.hashMb !== undefined) settings.hashMb = msg.settings.hashMb;
      if (msg.settings.maxDepthCap !== undefined) settings.maxDepthCap = msg.settings.maxDepthCap;
      const depthSelect = document.getElementById("rw-depth-select");
      if (depthSelect) depthSelect.value = String(settings.depth);
      syncAggressiveTheme();
      applySettingsVisibility();
      lastAnalyzedFen = "";
      scanAndAnalyze();
    }
  });

  const observer = new MutationObserver(() => {
    scheduleScan();
  });

  observer.observe(document.documentElement, {
    childList: true,
    subtree: true,
    attributes: true,
    attributeFilter: ["class", "style", "transform"]
  });

  // Periodic fallback check every 1.2s in case animations settle without mutations
  setInterval(() => {
    if (settings.enabled) scanAndAnalyze();
  }, 1200);
})();
