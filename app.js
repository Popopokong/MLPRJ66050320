// ═══════════════════════════════════════════════
//  Sudoku AI Coach — app.js
//  Features: Hint + History + Step-by-step Walkthrough
// ═══════════════════════════════════════════════

const API = 'http://127.0.0.1:8000';

// ── State ────────────────────────────────────────
let board    = Array(9).fill(null).map(() => Array(9).fill(0));
let given    = Array(9).fill(null).map(() => Array(9).fill(false));
let selected = null;
let busy     = false;

// Hint History
let hintHistory = [];   // [{step, row, col, digit, short, long, conf, technique}]

// Walkthrough
let walkSteps     = [];  // [{row, col, digit, explanation}] — ทุก step จนเสร็จ
let walkIndex     = 0;
let walkBoards    = [];  // snapshot board ก่อนแต่ละ step
let isWalkthrough = false;

// Session
let sessionStart = Date.now();
let nMistakes = 0, nHints = 0, nErases = 0, nMoves = 0;

// ── Puzzle Generator ─────────────────────────────
function shuffle(arr) {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr;
}

function isValidPlace(b, row, col, num) {
  for (let i = 0; i < 9; i++) {
    if (b[row][i] === num || b[i][col] === num) return false;
  }
  const br = 3*Math.floor(row/3), bc = 3*Math.floor(col/3);
  for (let r = br; r < br+3; r++)
    for (let c = bc; c < bc+3; c++)
      if (b[r][c] === num) return false;
  return true;
}

function fillBoard(b) {
  for (let r = 0; r < 9; r++) {
    for (let c = 0; c < 9; c++) {
      if (b[r][c] !== 0) continue;
      const nums = shuffle([1,2,3,4,5,6,7,8,9]);
      for (const n of nums) {
        if (isValidPlace(b, r, c, n)) {
          b[r][c] = n;
          if (fillBoard(b)) return true;
          b[r][c] = 0;
        }
      }
      return false;
    }
  }
  return true;
}

function generatePuzzle(clues) {
  const solved = Array(9).fill(null).map(() => Array(9).fill(0));
  fillBoard(solved);
  const puzzle = solved.map(r => [...r]);
  const cells  = shuffle([...Array(81).keys()]);
  let removed  = 0;
  for (const idx of cells) {
    if (removed >= 81 - clues) break;
    puzzle[Math.floor(idx/9)][idx%9] = 0;
    removed++;
  }
  return { puzzle, solved };
}

const DIFFICULTY = {
  easy:   { clues: 38 },
  medium: { clues: 30 },
  hard:   { clues: 22 },
};

let currentSolution = null;

// ── API Health ────────────────────────────────────
async function checkAPI() {
  const el = document.getElementById('api-status');
  try {
    const data = await (await fetch(`${API}/`)).json();
    el.textContent = data.model_loaded ? '✓ API + Model ready' : '⚠ Model not loaded';
    el.className   = 'api-status ' + (data.model_loaded ? 'ok' : 'fail');
  } catch {
    el.textContent = '✗ API offline';
    el.className   = 'api-status fail';
  }
}

// ── Grid ─────────────────────────────────────────
function buildGrid() {
  const grid = document.getElementById('sudoku-grid');
  grid.innerHTML = '';
  for (let r = 0; r < 9; r++) {
    for (let c = 0; c < 9; c++) {
      const cell     = document.createElement('div');
      cell.className = 'cell';
      cell.dataset.row = r;
      cell.dataset.col = c;
      cell.id          = `cell-${r}-${c}`;
      cell.addEventListener('click', () => {
        if (!isWalkthrough) selectCell(r, c);
      });
      grid.appendChild(cell);
    }
  }
}

function renderBoard() {
  for (let r = 0; r < 9; r++) {
    for (let c = 0; c < 9; c++) {
      const cell = document.getElementById(`cell-${r}-${c}`);
      cell.textContent = board[r][c] || '';
      cell.className   = 'cell';
      if (given[r][c]) cell.classList.add('given');
    }
  }
  updateStats();
}

function selectCell(r, c) {
  selected = { r, c };
  highlightSelection(r, c);
}

function highlightSelection(r, c) {
  document.querySelectorAll('.cell').forEach(cell => {
    cell.classList.remove('selected', 'same-num', 'same-group', 'hint-cell', 'walk-cell');
    const cr = +cell.dataset.row, cc = +cell.dataset.col;
    if (cr === r && cc === c) {
      cell.classList.add('selected');
    } else if (cr === r || cc === c ||
      (Math.floor(cr/3)===Math.floor(r/3) && Math.floor(cc/3)===Math.floor(c/3))) {
      cell.classList.add('same-group');
    }
    if (board[r][c] && board[cr][cc] === board[r][c]) cell.classList.add('same-num');
  });
}

function inputNum(n) {
  if (!selected || busy || isWalkthrough) return;
  const { r, c } = selected;
  if (given[r][c]) return;
  if (n === 0) { if (board[r][c] !== 0) nErases++; }
  else nMoves++;
  board[r][c] = n;
  const cell = document.getElementById(`cell-${r}-${c}`);
  cell.textContent = n || '';
  cell.className   = 'cell';
  updateStats();
  highlightSelection(r, c);
}

document.addEventListener('keydown', (e) => {
  if (!selected || busy || isWalkthrough) return;
  if (e.key >= '1' && e.key <= '9') { inputNum(+e.key); return; }
  if (['0','Backspace','Delete'].includes(e.key)) { inputNum(0); return; }
  const { r, c } = selected;
  if (e.key === 'ArrowRight') selectCell(r, Math.min(8, c+1));
  if (e.key === 'ArrowLeft')  selectCell(r, Math.max(0, c-1));
  if (e.key === 'ArrowDown')  selectCell(Math.min(8, r+1), c);
  if (e.key === 'ArrowUp')    selectCell(Math.max(0, r-1), c);
});

// ── Load Preset ───────────────────────────────────
function loadPreset(difficulty) {
  if (isWalkthrough) stopWalkthrough();
  setLog(`<span class="log-info">⚙ Generating ${difficulty.toUpperCase()} puzzle...</span>`);
  setTimeout(() => {
    const { puzzle, solved } = generatePuzzle(DIFFICULTY[difficulty].clues);
    currentSolution = solved;
    board = puzzle.map(r => [...r]);
    given = puzzle.map(r => r.map(v => v !== 0));
    renderBoard();
    updateProgress(0);
    hideHintCard();
    clearHistory();
    resetSessionStats();
    document.querySelectorAll('.preset-btn').forEach(b => b.classList.remove('active-preset'));
    document.getElementById(`btn-${difficulty}`).classList.add('active-preset');
    setLog(`<span class="log-success">✓ New ${difficulty.toUpperCase()} puzzle generated!</span>`);
  }, 10);
}

function resetSessionStats() {
  sessionStart = Date.now();
  nMistakes = nHints = nErases = nMoves = 0;
}

// ══════════════════════════════════════════════════
// HINT + HISTORY
// ══════════════════════════════════════════════════

async function getHint() {
  if (busy || isWalkthrough) return;
  busy = true;
  nHints++;

  const btn = document.getElementById('hint-btn');
  btn.textContent = '⏳ asking AI...';
  btn.disabled    = true;
  setLog('<span class="log-info">กำลังถาม AI coach...</span>');

  try {
    const res  = await fetch(`${API}/hint`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ board }),
    });

    if (!res.ok) {
      const err = await res.json();
      setLog(`<span class="log-warn">⚠ ${err.detail || 'API error'}</span>`);
      return;
    }

    const data = await res.json();

    // Show current hint card
    showHint(data);

    // Add to history
    addToHistory(data);

    // Highlight cell
    document.querySelectorAll('.cell').forEach(c => c.classList.remove('hint-cell'));
    document.getElementById(`cell-${data.row}-${data.col}`).classList.add('hint-cell');
    selectCell(data.row, data.col);

    setLog(`<span class="log-success">💡 Hint #${hintHistory.length}: R${data.row+1}C${data.col+1} = ${data.digit}</span>`);

  } catch {
    setLog(`<span class="log-warn">✗ เชื่อมต่อ API ไม่ได้ — ตรวจสอบ uvicorn</span>`);
  } finally {
    btn.textContent = '💡 GET HINT (AI)';
    btn.disabled    = false;
    busy = false;
  }
}

function showHint(data) {
  document.getElementById('hint-card').style.display = 'block';
  document.getElementById('hint-digit-badge').textContent     = data.digit;
  document.getElementById('hint-technique-badge').textContent =
    data.technique.replace(/_/g,' ').toUpperCase();
  document.getElementById('hint-short').textContent = data.reason_short;
  document.getElementById('hint-long').textContent  = data.reason_long;
  const pct = Math.round(data.confidence * 100);
  document.getElementById('conf-fill').style.width = pct + '%';
  document.getElementById('conf-pct').textContent  = pct + '%';
}

function hideHintCard() {
  document.getElementById('hint-card').style.display = 'none';
}

// ── History ───────────────────────────────────────
function addToHistory(data) {
  const step = hintHistory.length + 1;
  hintHistory.push({ step, ...data });

  const card = document.getElementById('history-card');
  card.style.display = 'block';

  const list = document.getElementById('hint-history-list');
  const item = document.createElement('div');
  item.className = 'history-item';
  item.dataset.step = step;
  item.innerHTML = `
    <div class="history-step-num">#${step}</div>
    <div class="history-digit">${data.digit}</div>
    <div class="history-detail">
      <div class="history-pos">R${data.row+1}C${data.col+1} — ${data.technique.replace(/_/g,' ')}</div>
      <div class="history-reason">${data.reason_short}</div>
    </div>
    <div class="history-conf">${Math.round(data.confidence*100)}%</div>
  `;
  // คลิกที่ history item → แสดง hint นั้นอีกครั้ง
  item.addEventListener('click', () => {
    showHint(data);
    document.querySelectorAll('.cell').forEach(c => c.classList.remove('hint-cell'));
    document.getElementById(`cell-${data.row}-${data.col}`).classList.add('hint-cell');
  });

  // เพิ่มข้างบนสุด (ใหม่สุดอยู่บน)
  list.insertBefore(item, list.firstChild);
}

function clearHistory() {
  hintHistory = [];
  document.getElementById('history-card').style.display = 'none';
  document.getElementById('hint-history-list').innerHTML = '';
}

// ══════════════════════════════════════════════════
// STEP-BY-STEP WALKTHROUGH
// ══════════════════════════════════════════════════

async function startWalkthrough() {
  if (busy) return;
  busy = true;

  const btn = document.getElementById('walk-btn');
  btn.textContent = '⏳ กำลังโหลด...';
  btn.disabled    = true;
  setLog('<span class="log-info">🎓 กำลังสร้าง walkthrough ทุกขั้นตอน...</span>');

  try {
    // เรียก /walkthrough endpoint ที่จะคืน steps ทั้งหมด
    const res  = await fetch(`${API}/walkthrough`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ board }),
    });

    if (!res.ok) {
      setLog(`<span class="log-warn">⚠ Walkthrough ไม่สำเร็จ</span>`);
      return;
    }

    const data = await res.json();
    walkSteps  = data.steps;   // [{row, col, digit, explanation, technique}]

    if (!walkSteps.length) {
      setLog('<span class="log-warn">⚠ Board อาจเต็มแล้ว หรือแก้ไม่ได้</span>');
      return;
    }

    // Snapshot board ก่อนแต่ละ step
    walkBoards = [];
    const tempBoard = board.map(r => [...r]);
    walkBoards.push(tempBoard.map(r => [...r]));
    for (const step of walkSteps) {
      tempBoard[step.row][step.col] = step.digit;
      walkBoards.push(tempBoard.map(r => [...r]));
    }

    // เข้า walkthrough mode
    isWalkthrough = true;
    walkIndex     = 0;
    clearHistory();

    document.getElementById('walkthrough-card').style.display = 'block';
    document.getElementById('hint-card').style.display        = 'none';
    document.getElementById('walk-total').textContent         = ` / ${walkSteps.length} steps`;

    renderWalkStep(0);
    setLog(`<span class="log-success">🎓 Walkthrough พร้อม — ${walkSteps.length} steps</span>`);

  } catch(e) {
    setLog(`<span class="log-warn">✗ เชื่อมต่อ API ไม่ได้</span>`);
  } finally {
    btn.textContent = '🎓 TEACH ME (Step-by-step)';
    btn.disabled    = false;
    busy = false;
  }
}

function renderWalkStep(idx) {
  const step     = walkSteps[idx];
  const prevBoard = walkBoards[idx];
  const nextBoard = walkBoards[idx + 1];

  // Restore board ถึง step นี้ (แสดงก่อนเติม)
  for (let r = 0; r < 9; r++)
    for (let c = 0; c < 9; c++)
      board[r][c] = prevBoard[r][c];
  renderBoard();

  // Mark cells ที่เติมไปแล้ว (walk-done)
  for (let i = 0; i < idx; i++) {
    const s = walkSteps[i];
    const cell = document.getElementById(`cell-${s.row}-${s.col}`);
    cell.classList.add('walk-done');
    cell.textContent = s.digit;
  }

  // Highlight cell ปัจจุบัน
  document.querySelectorAll('.cell').forEach(c => c.classList.remove('walk-cell'));
  document.getElementById(`cell-${step.row}-${step.col}`).classList.add('walk-cell');

  // Update panel
  document.getElementById('walk-step-num').textContent   = `Step ${idx + 1}`;
  document.getElementById('walk-explanation').textContent =
    `R${step.row+1}C${step.col+1} = ${step.digit}\n\n${step.explanation}`;

  // Buttons
  document.getElementById('walk-prev').disabled = (idx === 0);
  document.getElementById('walk-next').textContent =
    idx === walkSteps.length - 1 ? '✓ จบแล้ว!' : 'ถัดไป ▶';
  document.getElementById('walk-next').disabled = false;

  updateStats();
}

function walkNext() {
  if (walkIndex >= walkSteps.length - 1) {
    // จบแล้ว → เติมทุกช่อง
    finishWalkthrough();
    return;
  }
  walkIndex++;
  renderWalkStep(walkIndex);
}

function walkPrev() {
  if (walkIndex <= 0) return;
  walkIndex--;
  renderWalkStep(walkIndex);
}

function finishWalkthrough() {
  // เติมทุกช่องให้เสร็จ
  for (let r = 0; r < 9; r++)
    for (let c = 0; c < 9; c++)
      board[r][c] = walkBoards[walkSteps.length][r][c];
  renderBoard();
  document.querySelectorAll('.cell').forEach(cell => {
    if (!given[+cell.dataset.row][+cell.dataset.col])
      cell.classList.add('walk-done');
  });
  setLog('<span class="log-success">🎓 Walkthrough เสร็จแล้ว! เรียนรู้ได้ไหมครับ?</span>');
  document.getElementById('walk-next').disabled = true;
  document.getElementById('walk-prev').disabled = true;
}

function stopWalkthrough() {
  isWalkthrough = false;
  walkSteps     = [];
  walkBoards    = [];
  walkIndex     = 0;
  document.getElementById('walkthrough-card').style.display = 'none';
  document.querySelectorAll('.cell').forEach(c => c.classList.remove('walk-cell', 'walk-done'));
  setLog('ออกจาก Teach Me mode');
}

// ── Solve ─────────────────────────────────────────
async function solveBoard() {
  if (busy || isWalkthrough) return;
  busy = true;
  const btn = document.getElementById('solve-btn');
  btn.textContent = '⏳ SOLVING...';
  btn.disabled    = true;
  setLog('<span class="log-info">กำลังส่ง board เข้า ML model...</span>');
  const t0 = performance.now();
  try {
    const res  = await fetch(`${API}/solve`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ board }),
    });
    const data = await res.json();
    if (!data.solvable) { setLog('<span class="log-warn">⚠ Board นี้ไม่มีคำตอบ</span>'); return; }
    await animateSolution(data.solution);
    const elapsed = Math.round(performance.now() - t0);
    document.getElementById('stat-time').textContent = elapsed;
    setLog(`<span class="log-success">✓ แก้ได้ใน ${elapsed}ms — method: ${data.method}</span>`);
  } catch {
    setLog('<span class="log-warn">⚠ API ไม่ตอบ — ใช้ local solver</span>');
    await solveLocal();
  } finally {
    btn.textContent = '▶ SOLVE WITH AI';
    btn.disabled    = false;
    busy = false;
  }
}

async function animateSolution(solution) {
  const cells = [];
  for (let r = 0; r < 9; r++)
    for (let c = 0; c < 9; c++)
      if (!given[r][c] && solution[r][c]) cells.push({r,c,v:solution[r][c]});
  cells.sort(() => Math.random() - 0.5);
  for (let i = 0; i < cells.length; i++) {
    const {r,c,v} = cells[i];
    board[r][c] = v;
    const cell  = document.getElementById(`cell-${r}-${c}`);
    cell.textContent = v;
    cell.className   = 'cell solved-cell';
    updateProgress(Math.round((i+1)/cells.length*100));
    await sleep(Math.max(8, 40 - Math.floor(i/5)*3));
  }
  updateStats();
}

function backtrack(b) {
  for (let r = 0; r < 9; r++)
    for (let c = 0; c < 9; c++)
      if (b[r][c] === 0) {
        for (let n = 1; n <= 9; n++)
          if (isValidPlace(b,r,c,n)) {
            b[r][c] = n;
            if (backtrack(b)) return true;
            b[r][c] = 0;
          }
        return false;
      }
  return true;
}

async function solveLocal() {
  const sol = board.map(r => [...r]);
  if (!backtrack(sol)) { setLog('<span class="log-warn">⚠ แก้ไม่ได้</span>'); return; }
  await animateSolution(sol);
  setLog('<span class="log-success">✓ แก้ด้วย local backtracking</span>');
}

// ── Validate ──────────────────────────────────────
function validateBoard() {
  let errors = 0;
  document.querySelectorAll('.cell').forEach(c => c.classList.remove('error-cell'));
  for (let r = 0; r < 9; r++) {
    for (let c = 0; c < 9; c++) {
      if (!board[r][c]) continue;
      const num = board[r][c];
      board[r][c] = 0;
      if (!isValidPlace(board,r,c,num)) {
        document.getElementById(`cell-${r}-${c}`).classList.add('error-cell');
        errors++;
      }
      board[r][c] = num;
    }
  }
  setLog(errors === 0
    ? '<span class="log-success">✓ Board ถูกต้องทุก cell!</span>'
    : `<span class="log-warn">⚠ พบ ${errors} cell ที่ขัดแย้งกัน</span>`);
}

// ── Clear ─────────────────────────────────────────
function clearBoard() {
  if (isWalkthrough) stopWalkthrough();
  board = Array(9).fill(null).map(() => Array(9).fill(0));
  given = Array(9).fill(null).map(() => Array(9).fill(false));
  currentSolution = null;
  renderBoard();
  updateProgress(0);
  hideHintCard();
  clearHistory();
  setLog('ล้าง board เรียบร้อย');
}

// ── Helpers ───────────────────────────────────────
const sleep = ms => new Promise(r => setTimeout(r, ms));

function setLog(html) { document.getElementById('log').innerHTML = html; }

function updateProgress(pct) {
  document.getElementById('prog-fill').style.width = pct + '%';
  document.getElementById('prog-pct').textContent  = pct + '%';
}

function updateStats() {
  let filled = 0, empty = 0;
  for (let r = 0; r < 9; r++)
    for (let c = 0; c < 9; c++)
      board[r][c] ? filled++ : empty++;
  document.getElementById('stat-filled').textContent = filled;
  document.getElementById('stat-empty').textContent  = empty;
  updateProgress(Math.round(filled/81*100));
}

// ── Init ──────────────────────────────────────────
buildGrid();
loadPreset('easy');
checkAPI();