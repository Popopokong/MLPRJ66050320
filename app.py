"""
app.py — FastAPI Backend (AI Coach API)
========================================
รวมทุก component เป็น REST API

Endpoints:
  POST /hint        ← ขอ hint ทีละ step (ML + LLM)
  POST /solve       ← แก้ puzzle ทั้งหมด (ML)
  POST /validate    ← ตรวจสอบ board
  POST /session/end ← ส่ง session stats → รับ skill report

Run:
  pip install fastapi uvicorn python-dotenv
  uvicorn app:app --reload --port 8000

จากนั้น web (index.html) เรียก fetch("http://localhost:8000/hint", ...)
"""

from __future__ import annotations
import os
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional
import numpy as np

from solver import (
    solve, find_next_logical_step,
    is_board_valid, get_candidates
)
from ml_model import SudokuNet, SudokuPredictor, load_model
from llm_explainer import LLMExplainer
from player_analyzer import PlayerAnalyzer, SessionStats


# ─────────────────────────────────────────────
# App Setup
# ─────────────────────────────────────────────

app = FastAPI(
    title="Sudoku AI Coach API",
    description="ML + LLM powered Sudoku assistant",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # ใน production ควรระบุ origin จริง
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────
# Load Models (startup)
# ─────────────────────────────────────────────

DEVICE = 'mps' if torch.backends.mps.is_available() else 'cpu'
MODEL_PATH = os.getenv("MODEL_PATH", "sudoku_model.pt")

predictor: Optional[SudokuPredictor] = None
explainer: Optional[LLMExplainer]    = None
analyzer  = PlayerAnalyzer()


@app.on_event("startup")
async def startup():
    global predictor, explainer

    # Load ML model
    if os.path.exists(MODEL_PATH):
        model, _ = load_model(MODEL_PATH, device=DEVICE)
        predictor = SudokuPredictor(model, device=DEVICE)
        print(f"✓ ML model loaded from {MODEL_PATH} ({DEVICE})")
    else:
        print(f"⚠ Model not found at {MODEL_PATH}. Run ml_model.py first.")

    # Load LLM explainer (fallback ถ้าไม่มี API key)
    explainer = LLMExplainer()
    print("✓ LLM explainer ready")


# ─────────────────────────────────────────────
# Request / Response Schemas
# ─────────────────────────────────────────────

Board9x9 = list[list[int]]   # type alias


class HintRequest(BaseModel):
    board:    Board9x9 = Field(..., description="9x9 board, 0=empty")
    solution: Optional[Board9x9] = Field(None, description="Solution for validation")

    class Config:
        json_schema_extra = {"example": {
            "board": [[5,3,0,0,7,0,0,0,0],[6,0,0,1,9,5,0,0,0],
                      [0,9,8,0,0,0,0,6,0],[8,0,0,0,6,0,0,0,3],
                      [4,0,0,8,0,3,0,0,1],[7,0,0,0,2,0,0,0,6],
                      [0,6,0,0,0,0,2,8,0],[0,0,0,4,1,9,0,0,5],
                      [0,0,0,0,8,0,0,7,9]]
        }}


class HintResponse(BaseModel):
    row:          int
    col:          int
    digit:        int
    confidence:   float
    hint_text:    str
    reason_short: str
    reason_long:  str
    technique:    str
    used_llm:     bool


class SolveRequest(BaseModel):
    board: Board9x9


class SolveResponse(BaseModel):
    solvable:  bool
    solution:  Optional[Board9x9]
    method:    str   # 'ml' | 'backtrack' | 'failed'


class ValidateRequest(BaseModel):
    board: Board9x9


class ValidateResponse(BaseModel):
    valid:       bool
    error_cells: list[tuple[int, int]]   # cells ที่มี conflict


class SessionEndRequest(BaseModel):
    duration_sec:  float
    n_moves:       int
    n_mistakes:    int
    n_hints:       int
    n_erases:      int
    completed:     bool
    n_clues:       int
    difficulty:    str = "medium"


class SessionEndResponse(BaseModel):
    level:          str
    total_score:    float
    speed_score:    float
    accuracy_score: float
    hint_score:     float
    strengths:      list[str]
    improvements:   list[str]
    feedback:       list[str]


# ─────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────

@app.get("/")
async def root():
    return {
        "status": "ok",
        "model_loaded": predictor is not None,
        "device": DEVICE,
    }


@app.post("/hint", response_model=HintResponse)
async def get_hint(req: HintRequest):
    """
    ขอ hint ทีละ step

    Logic:
      1. ลองหา logical step ก่อน (Naked/Hidden Single)
      2. ถ้าหาไม่ได้ ใช้ ML model แนะนำ
      3. ส่งให้ LLM อธิบาย
    """
    board = req.board

    if not is_board_valid(board):
        raise HTTPException(status_code=400, detail="Board has conflicts")

    # Step 1: Logical step (มีเหตุผลชัด → LLM อธิบายดีกว่า)
    logical_step = find_next_logical_step(board)
    ml_confidence = 1.0

    if logical_step:
        step = logical_step
    elif predictor:
        # Step 2: ML prediction
        ml_pred = predictor.predict_next(board)
        if not ml_pred:
            raise HTTPException(status_code=400, detail="No empty cells")
        from solver import SolveStep
        step = SolveStep(
            row=ml_pred.row, col=ml_pred.col,
            digit=ml_pred.digit,
            reason=f"ml_prediction"
        )
        ml_confidence = ml_pred.confidence
    else:
        # Fallback: Backtracking
        result = solve(board)
        if not result.solvable or not result.steps:
            raise HTTPException(status_code=400, detail="Puzzle unsolvable")
        step = result.steps[0]

    # Step 3: LLM explanation
    exp = explainer.explain(board, step, ml_confidence=ml_confidence)

    return HintResponse(
        row          = step.row,
        col          = step.col,
        digit        = step.digit,
        confidence   = ml_confidence,
        hint_text    = exp.hint_text,
        reason_short = exp.reason_short,
        reason_long  = exp.reason_long,
        technique    = exp.technique,
        used_llm     = not exp.fallback,
    )


@app.post("/solve", response_model=SolveResponse)
async def solve_puzzle(req: SolveRequest):
    """
    แก้ puzzle ทั้งหมด

    ลอง ML ก่อน ถ้าไม่ได้ผล fallback ไป backtracking
    """
    board = req.board

    if not is_board_valid(board):
        raise HTTPException(status_code=400, detail="Board has conflicts")

    # Try ML
    if predictor:
        ml_result = predictor.solve(board)
        if is_board_valid(ml_result.tolist()):
            return SolveResponse(
                solvable=True,
                solution=ml_result.tolist(),
                method='ml'
            )

    # Fallback: Backtracking
    result = solve(board)
    if result.solvable:
        return SolveResponse(
            solvable=True,
            solution=result.solution,
            method='backtrack'
        )

    return SolveResponse(solvable=False, solution=None, method='failed')


@app.post("/validate", response_model=ValidateResponse)
async def validate_board(req: ValidateRequest):
    """
    ตรวจสอบ board ว่ามี conflict ไหม
    คืน error_cells list ของ cell ที่ผิด
    """
    board = req.board
    error_cells = []

    for r in range(9):
        for c in range(9):
            if board[r][c] == 0:
                continue
            digit = board[r][c]
            board[r][c] = 0
            if not is_board_valid([[board[r][c] if not (r2==r and c2==c) else digit
                                     for c2 in range(9)] for r2 in range(9)]):
                error_cells.append((r, c))
            board[r][c] = digit

    # Simpler check
    error_cells = []
    for r in range(9):
        for c in range(9):
            if board[r][c] == 0:
                continue
            n = board[r][c]
            board[r][c] = 0
            if not any(
                (n in board[r]) or
                (n in [board[rr][c] for rr in range(9)]) or
                (n in [board[3*(r//3)+dr][3*(c//3)+dc]
                       for dr in range(3) for dc in range(3)])
            ):
                pass
            else:
                error_cells.append([r, c])
            board[r][c] = n

    return ValidateResponse(valid=len(error_cells)==0, error_cells=error_cells)


@app.post("/session/end", response_model=SessionEndResponse)
async def end_session(req: SessionEndRequest):
    """
    รับ session stats → วิเคราะห์ฝีมือ → คืน skill report
    """
    stats = SessionStats(
        duration_sec  = req.duration_sec,
        n_moves       = req.n_moves,
        n_mistakes    = req.n_mistakes,
        n_hints       = req.n_hints,
        n_erases      = req.n_erases,
        completed     = req.completed,
        n_clues       = req.n_clues,
        difficulty    = req.difficulty,
    )

    report = analyzer.analyze(stats)

    return SessionEndResponse(
        level          = report.level.value,
        total_score    = report.total_score,
        speed_score    = report.speed_score,
        accuracy_score = report.accuracy_score,
        hint_score     = report.hint_score,
        strengths      = report.strengths,
        improvements   = report.improvements,
        feedback       = report.feedback,
    )




# ── Walkthrough Schema ─────────────────────────
class WalkthroughStep(BaseModel):
    row:         int
    col:         int
    digit:       int
    technique:   str
    explanation: str

class WalkthroughResponse(BaseModel):
    steps: list[WalkthroughStep]
    total: int


@app.post("/walkthrough", response_model=WalkthroughResponse)
async def get_walkthrough(req: HintRequest):
    """
    สร้าง walkthrough ทุกขั้นตอนตั้งแต่ต้นจนจบ
    แต่ละ step มีคำอธิบายจาก LLM

    ใช้ backtracking solver หา solution ก่อน
    แล้วไล่อธิบายทีละ step
    """
    import copy
    board = [row[:] for row in req.board]

    if not is_board_valid(board):
        raise HTTPException(status_code=400, detail="Board has conflicts")

    # Solve ด้วย backtracking เพื่อหา solution
    result = solve(board)
    if not result.solvable:
        raise HTTPException(status_code=400, detail="Puzzle unsolvable")

    # ไล่หา logical steps ทีละ step จนเต็ม
    working_board = [row[:] for row in req.board]
    steps = []
    max_steps = 81

    for _ in range(max_steps):
        # หา empty cells
        empty = [(r, c) for r in range(9) for c in range(9) if working_board[r][c] == 0]
        if not empty:
            break

        # ลอง logical step ก่อน
        from solver import SolveStep
        logical = find_next_logical_step(working_board)

        if logical:
            step_obj = logical
            ml_conf  = 1.0
        elif predictor:
            ml_pred  = predictor.predict_next(working_board)
            if not ml_pred:
                break
            step_obj = SolveStep(
                row=ml_pred.row, col=ml_pred.col,
                digit=ml_pred.digit, reason="ml_prediction"
            )
            ml_conf = ml_pred.confidence
        else:
            # fallback: ใช้ solution โดยตรง
            r, c = empty[0]
            step_obj = SolveStep(
                row=r, col=c,
                digit=result.solution[r][c],
                reason="backtrack"
            )
            ml_conf = 0.8

        # LLM อธิบาย
        exp = explainer.explain(working_board, step_obj, ml_confidence=ml_conf)

        steps.append(WalkthroughStep(
            row=step_obj.row,
            col=step_obj.col,
            digit=step_obj.digit,
            technique=exp.technique,
            explanation=exp.reason_long,
        ))

        # เติมลงใน working board
        working_board[step_obj.row][step_obj.col] = step_obj.digit

    return WalkthroughResponse(steps=steps, total=len(steps))

# ─────────────────────────────────────────────
# Run
# ─────────────────────────────────────────────

if __name__ == '__main__':
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)