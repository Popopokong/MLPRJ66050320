"""
solver.py — Backtracking Sudoku Solver
=======================================
ส่วนนี้ไม่ใช่ ML แต่เป็น "ground truth engine"
ใช้สำหรับ:
  - ตรวจสอบว่า board ถูกต้องไหม
  - หาคำตอบที่ correct สำหรับ LLM ใช้อ้างอิง
  - generate training data สำหรับ ML model
"""

from __future__ import annotations
import numpy as np
from copy import deepcopy
import random
from dataclasses import dataclass
from typing import Optional


# Data Types

Board = list[list[int]]   # 9x9, 0 = empty


@dataclass
class SolveStep:
    """ขั้นตอนเดียวในการแก้ Sudoku"""
    row:    int
    col:    int
    digit:  int
    reason: str   # ใช้ให้ LLM เข้าใจ context


@dataclass
class SolveResult:
    solvable:  bool
    solution:  Optional[Board]
    steps:     list[SolveStep]   
    n_steps:   int



# Core Validation


def is_valid_placement(board: Board, row: int, col: int, digit: int) -> bool:
    """ตรวจสอบว่าใส่ digit ที่ (row, col) ได้ไหม"""
    # Row
    if digit in board[row]:
        return False
    # Column
    if digit in [board[r][col] for r in range(9)]:
        return False
    # 3x3 Box
    box_r, box_c = 3 * (row // 3), 3 * (col // 3)
    for r in range(box_r, box_r + 3):
        for c in range(box_c, box_c + 3):
            if board[r][c] == digit:
                return False
    return True


def is_board_valid(board: Board) -> bool:
    """ตรวจสอบ board ทั้งหมดว่าไม่มี conflict"""
    for r in range(9):
        for c in range(9):
            if board[r][c] == 0:
                continue
            digit = board[r][c]
            board[r][c] = 0
            valid = is_valid_placement(board, r, c, digit)
            board[r][c] = digit
            if not valid:
                return False
    return True


def get_candidates(board: Board, row: int, col: int) -> set[int]:
    """หาตัวเลขที่สามารถใส่ได้ใน cell นี้"""
    if board[row][col] != 0:
        return set()
    used = set()
    used.update(board[row])
    used.update(board[r][col] for r in range(9))
    box_r, box_c = 3 * (row // 3), 3 * (col // 3)
    for r in range(box_r, box_r + 3):
        for c in range(box_c, box_c + 3):
            used.add(board[r][c])
    return set(range(1, 10)) - used



# Constraint-based Logical Moves
# (ใช้หา "hint" ที่มีเหตุผลชัดเจน สำหรับ LLM)


def find_naked_single(board: Board) -> Optional[SolveStep]:
    """
    Naked Single: cell ที่มี candidate ได้แค่ตัวเดียว
    เป็น move ที่ง่ายที่สุดและอธิบายง่ายที่สุด
    """
    for r in range(9):
        for c in range(9):
            if board[r][c] != 0:
                continue
            candidates = get_candidates(board, r, c)
            if len(candidates) == 1:
                digit = next(iter(candidates))
                return SolveStep(
                    row=r, col=c, digit=digit,
                    reason=f"naked_single: only {digit} fits in R{r+1}C{c+1}"
                )
    return None


def find_hidden_single(board: Board) -> Optional[SolveStep]:
    """
    Hidden Single: ใน row/col/box มี digit ที่ใส่ได้แค่ที่เดียว
    """
    # Check rows
    for r in range(9):
        for digit in range(1, 10):
            if digit in board[r]:
                continue
            possible_cols = [c for c in range(9)
                             if board[r][c] == 0 and is_valid_placement(board, r, c, digit)]
            if len(possible_cols) == 1:
                c = possible_cols[0]
                return SolveStep(
                    row=r, col=c, digit=digit,
                    reason=f"hidden_single_row: {digit} can only go in R{r+1}C{c+1} (row {r+1})"
                )

    # Check columns
    for c in range(9):
        col_vals = [board[r][c] for r in range(9)]
        for digit in range(1, 10):
            if digit in col_vals:
                continue
            possible_rows = [r for r in range(9)
                             if board[r][c] == 0 and is_valid_placement(board, r, c, digit)]
            if len(possible_rows) == 1:
                r = possible_rows[0]
                return SolveStep(
                    row=r, col=c, digit=digit,
                    reason=f"hidden_single_col: {digit} can only go in R{r+1}C{c+1} (col {c+1})"
                )

    # Check 3x3 boxes
    for box_r in range(3):
        for box_c in range(3):
            box_vals = [board[box_r*3+r][box_c*3+c]
                        for r in range(3) for c in range(3)]
            for digit in range(1, 10):
                if digit in box_vals:
                    continue
                possible = [
                    (box_r*3+r, box_c*3+c)
                    for r in range(3) for c in range(3)
                    if board[box_r*3+r][box_c*3+c] == 0
                    and is_valid_placement(board, box_r*3+r, box_c*3+c, digit)
                ]
                if len(possible) == 1:
                    r, c = possible[0]
                    return SolveStep(
                        row=r, col=c, digit=digit,
                        reason=f"hidden_single_box: {digit} can only go in R{r+1}C{c+1} (box {box_r+1},{box_c+1})"
                    )
    return None


def find_next_logical_step(board: Board) -> Optional[SolveStep]:
    """
    หา move ถัดไปที่มีเหตุผลชัดที่สุด (สำหรับ hint)
    ลำดับ: Naked Single → Hidden Single → None (ต้องใช้ backtracking)
    """
    step = find_naked_single(board)
    if step:
        return step
    step = find_hidden_single(board)
    if step:
        return step
    return None



# Full Backtracking Solver (with step recording)


def _backtrack(board: Board, steps: list[SolveStep]) -> bool:
    """Recursive backtracking — บันทึก steps ด้วย"""
    # MRV heuristic: เลือก cell ที่มี candidates น้อยที่สุดก่อน
    best_cell = None
    best_candidates = None
    min_count = 10

    for r in range(9):
        for c in range(9):
            if board[r][c] != 0:
                continue
            cands = get_candidates(board, r, c)
            if not cands:
                return False   # dead end
            if len(cands) < min_count:
                min_count = len(cands)
                best_cell = (r, c)
                best_candidates = cands

    if best_cell is None:
        return True   # solved!

    r, c = best_cell
    for digit in sorted(best_candidates):
        board[r][c] = digit
        steps.append(SolveStep(row=r, col=c, digit=digit, reason='backtrack'))
        if _backtrack(board, steps):
            return True
        board[r][c] = 0
        steps.pop()

    return False


def solve(board: Board) -> SolveResult:
    """
    แก้ Sudoku และคืน SolveResult พร้อม steps

    ใช้ MRV (Minimum Remaining Values) heuristic
    เพื่อลด branching factor ก่อน backtrack
    """
    if not is_board_valid(board):
        return SolveResult(solvable=False, solution=None, steps=[], n_steps=0)

    solution = deepcopy(board)
    steps: list[SolveStep] = []

    solvable = _backtrack(solution, steps)
    return SolveResult(
        solvable=solvable,
        solution=solution if solvable else None,
        steps=steps,
        n_steps=len(steps)
    )


# ─────────────────────────────────────────────
# Data Generation (สำหรับ train ML model)
# ─────────────────────────────────────────────

def generate_full_board() -> Board:
    """สร้าง solved board แบบ random"""
    board = [[0] * 9 for _ in range(9)]
    nums = list(range(1, 10))
    # เติม diagonal boxes ก่อน (independent กัน → ไม่ต้อง backtrack)
    for i in range(0, 9, 3):
        random.shuffle(nums)
        for r in range(3):
            for c in range(3):
                board[i + r][i + c] = nums[r * 3 + c]
    _backtrack(board, [])
    return board


def create_puzzle(solution: Board, num_clues: int = 30) -> Board:
    """ลบตัวเลขออกจาก solution เพื่อสร้าง puzzle"""
    puzzle = deepcopy(solution)
    cells = [(r, c) for r in range(9) for c in range(9)]
    random.shuffle(cells)
    for r, c in cells[:81 - num_clues]:
        puzzle[r][c] = 0
    return puzzle


def generate_dataset(n_samples: int = 50000,
                     clues_range: tuple = (25, 40)) -> tuple[np.ndarray, np.ndarray]:
    """สร้าง dataset (puzzles, solutions)"""
    puzzles, solutions = [], []
    for _ in range(n_samples):
        sol = generate_full_board()
        clues = random.randint(*clues_range)
        puz = create_puzzle(sol, clues)
        puzzles.append(puz)
        solutions.append(sol)
    return np.array(puzzles), np.array(solutions)


# Quick Test


if __name__ == '__main__':
    test_board = [
        [5,3,0, 0,7,0, 0,0,0],
        [6,0,0, 1,9,5, 0,0,0],
        [0,9,8, 0,0,0, 0,6,0],
        [8,0,0, 0,6,0, 0,0,3],
        [4,0,0, 8,0,3, 0,0,1],
        [7,0,0, 0,2,0, 0,0,6],
        [0,6,0, 0,0,0, 2,8,0],
        [0,0,0, 4,1,9, 0,0,5],
        [0,0,0, 0,8,0, 0,7,9],
    ]

    result = solve(test_board)
    print(f"Solvable: {result.solvable}")
    print(f"Steps:    {result.n_steps}")

    hint = find_next_logical_step(test_board)
    if hint:
        print(f"Next hint: R{hint.row+1}C{hint.col+1} = {hint.digit}  ({hint.reason})")
