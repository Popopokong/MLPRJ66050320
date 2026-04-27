"""
llm_explainer.py — LLM-based Move Explainer (Google Gemini)
=============================================================
ML model บอกว่า "ใส่เลขอะไร"
Gemini บอกว่า "ทำไม — คิดยังไง — ทำไมต้องเริ่มช่องนี้"

Dependencies:
  pip install google-generativeai python-dotenv
  ใส่ GEMINI_API_KEY ใน .env
"""

from __future__ import annotations
import os
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from dataclasses import dataclass
from typing import Optional

try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False

from solver import SolveStep, get_candidates


# Data Types


@dataclass
class Explanation:
    hint_text:    str
    reason_short: str
    reason_long:  str
    technique:    str
    confidence:   float
    fallback:     bool


# Board Analysis Helpers


def _get_row_nums(board, row: int) -> list[int]:
    return sorted(set(v for v in board[row] if v != 0))

def _get_col_nums(board, col: int) -> list[int]:
    return sorted(set(board[r][col] for r in range(9) if board[r][col] != 0))

def _get_box_nums(board, row: int, col: int) -> list[int]:
    br, bc = 3 * (row // 3), 3 * (col // 3)
    nums = [board[r][c] for r in range(br, br+3)
                         for c in range(bc, bc+3) if board[r][c] != 0]
    return sorted(set(nums))

def _all_used(board, row: int, col: int) -> list[int]:
    used = set(_get_row_nums(board, row))
    used |= set(_get_col_nums(board, col))
    used |= set(_get_box_nums(board, row, col))
    return sorted(used)

def _count_empty(board) -> int:
    return sum(1 for r in range(9) for c in range(9) if board[r][c] == 0)

def _count_empty_row(board, row): return sum(1 for v in board[row] if v == 0)
def _count_empty_col(board, col): return sum(1 for r in range(9) if board[r][col] == 0)
def _count_empty_box(board, row, col):
    br, bc = 3*(row//3), 3*(col//3)
    return sum(1 for r in range(br,br+3) for c in range(bc,bc+3) if board[r][c]==0)


def _build_cell_context(board, row: int, col: int, digit: int) -> dict:
    r, c         = row + 1, col + 1
    candidates   = sorted(get_candidates(board, row, col))
    row_nums     = _get_row_nums(board, row)
    col_nums     = _get_col_nums(board, col)
    box_nums     = _get_box_nums(board, row, col)
    all_used     = _all_used(board, row, col)
    box_r        = (row // 3) + 1
    box_c        = (col // 3) + 1

    why_this_cell = []
    if len(candidates) == 1:
        why_this_cell.append(f"มี candidate เหลือแค่ตัวเดียว ({digit}) — ง่ายที่สุดในกระดาน")
    else:
        why_this_cell.append(f"มี candidate เหลือ {len(candidates)} ตัว ({', '.join(map(str, candidates))})")

    why_this_cell.append(
        f"แถว {r} ว่างอยู่ {_count_empty_row(board,row)} ช่อง, "
        f"คอลัมน์ {c} ว่างอยู่ {_count_empty_col(board,col)} ช่อง, "
        f"กล่อง ({box_r},{box_c}) ว่างอยู่ {_count_empty_box(board,row,col)} ช่อง"
    )

    return {
        'r': r, 'c': c, 'digit': digit,
        'candidates': candidates,
        'row_nums': row_nums,
        'col_nums': col_nums,
        'box_nums': box_nums,
        'all_used': all_used,
        'box_r': box_r, 'box_c': box_c,
        'why_this_cell': why_this_cell,
        'total_empty': _count_empty(board),
    }


def _board_to_text(board) -> str:
    lines = []
    for r in range(9):
        row_str = ""
        for c in range(9):
            val = board[r][c]
            row_str += str(val) if val != 0 else '.'
            if c in [2, 5]:   row_str += " | "
            elif c < 8:       row_str += " "
        lines.append(row_str)
        if r in [2, 5]:
            lines.append("- - - + - - - + - - -")
    return "\n".join(lines)


def _describe_reason(reason_code: str, row: int, col: int, digit: int) -> str:
    r, c = row + 1, col + 1
    if 'naked_single'      in reason_code: return f"Naked Single: R{r}C{c} มีตัวเลขที่เป็นไปได้แค่ตัวเดียวคือ {digit}"
    elif 'hidden_single_row' in reason_code: return f"Hidden Single (แถว {r}): เลข {digit} ใส่ได้แค่ที่ R{r}C{c}"
    elif 'hidden_single_col' in reason_code: return f"Hidden Single (คอลัมน์ {c}): เลข {digit} ใส่ได้แค่ที่ R{r}C{c}"
    elif 'hidden_single_box' in reason_code:
        box = f"{(row//3)+1},{(col//3)+1}"
        return f"Hidden Single (กล่อง {box}): เลข {digit} ใส่ได้แค่ที่ R{r}C{c}"
    else: return f"ML Model แนะนำ: ใส่ {digit} ที่ R{r}C{c}"



# Fallback (ไม่ต้องใช้ LLM — ละเอียดอยู่แล้ว)


def _build_fallback(ctx: dict, reason: str, confidence: float) -> str:
    r, c, d = ctx['r'], ctx['c'], ctx['digit']
    lines = []

    lines.append(f"🎯 ทำไมเริ่มที่ R{r}C{c}?")
    for why in ctx['why_this_cell']:
        lines.append(f"   → {why}")

    lines.append(f"\n🔍 วิเคราะห์ช่อง R{r}C{c}:")
    if ctx['row_nums']:
        lines.append(f"   แถว {r}          มีเลข: {ctx['row_nums']} → ตัดออกได้")
    if ctx['col_nums']:
        lines.append(f"   คอลัมน์ {c}       มีเลข: {ctx['col_nums']} → ตัดออกได้")
    if ctx['box_nums']:
        lines.append(f"   กล่อง ({ctx['box_r']},{ctx['box_c']}) มีเลข: {ctx['box_nums']} → ตัดออกได้")
    lines.append(f"\n   รวมตัดออก  : {ctx['all_used']}")
    lines.append(f"   เหลือ candidate: {ctx['candidates']}")

    lines.append(f"\n✅ สรุป:")
    if 'naked_single' in reason:
        lines.append(f"   R{r}C{c} เหลือแค่ {d} ตัวเดียว → ใส่ได้เลย!")
    elif 'hidden_single_row' in reason:
        lines.append(f"   เลข {d} ต้องอยู่ในแถว {r} แต่ช่องอื่นถูกบล็อกหมด")
        lines.append(f"   → R{r}C{c} เป็นที่เดียวที่ใส่ {d} ได้ในแถวนี้")
    elif 'hidden_single_col' in reason:
        lines.append(f"   เลข {d} ต้องอยู่ในคอลัมน์ {c} แต่ช่องอื่นถูกบล็อกหมด")
        lines.append(f"   → R{r}C{c} เป็นที่เดียวที่ใส่ {d} ได้ในคอลัมน์นี้")
    elif 'hidden_single_box' in reason:
        lines.append(f"   เลข {d} ต้องอยู่ในกล่อง ({ctx['box_r']},{ctx['box_c']}) แต่ช่องอื่นถูกบล็อกหมด")
        lines.append(f"   → R{r}C{c} เป็นที่เดียวที่ใส่ {d} ได้ในกล่องนี้")
    else:
        lines.append(f"   ML model มั่นใจ {confidence:.0%} ว่าช่องนี้คือ {d}")

    lines.append(f"\n   กระดานยังเหลืออีก {ctx['total_empty']} ช่อง")
    return "\n".join(lines)



# Gemini Explainer


SYSTEM_PROMPT = """คุณเป็น Sudoku coach ผู้เชี่ยวชาญ อธิบายภาษาไทย
สไตล์: เหมือนครูที่อธิบายการคิดทีละขั้น ไม่ใช่แค่บอกคำตอบ

โครงสร้างคำอธิบาย (ทำตามนี้เสมอ):
1. "ทำไมเริ่มช่องนี้" — บอกว่าช่องนี้พิเศษยังไง
2. "วิเคราะห์ช่องนี้" — บอกว่า row/col/box มีเลขอะไรแล้ว ตัดตัวไหนออกได้บ้าง
3. "สรุป" — เลขนี้ถูกต้องเพราะอะไร

ใช้ emoji 🎯 🔍 ✅ นำแต่ละส่วน
ความยาว: 5-8 ประโยค ละเอียดแต่ไม่ยืดเยื้อ"""


class LLMExplainer:

    def __init__(self, api_key: Optional[str] = None,
                 model: str = "gemini-1.5-flash"):
        self.model_name = model
        self._model     = None

        if not GEMINI_AVAILABLE:
            print("⚠ google-generativeai not installed.")
            print("  รัน: pip install google-generativeai")
            return

        key = api_key or os.getenv("GEMINI_API_KEY")
        if not key:
            print("⚠ GEMINI_API_KEY not found.")
            print("  ใส่ใน .env: GEMINI_API_KEY=AIzaSy...")
            return

        genai.configure(api_key=key)
        self._model = genai.GenerativeModel(
            model_name=model,
            system_instruction=SYSTEM_PROMPT,
        )
        print(f"✓ Gemini ready ({model})")

    def explain(self, board, step: SolveStep,
                ml_confidence: float = 1.0) -> Explanation:

        short     = _describe_reason(step.reason, step.row, step.col, step.digit)
        technique = step.reason.split(':')[0] if ':' in step.reason else step.reason
        hint_text = f"ใส่เลข {step.digit} ที่แถว {step.row+1} คอลัมน์ {step.col+1}"
        ctx       = _build_cell_context(board, step.row, step.col, step.digit)

        if self._model is None:
            return Explanation(
                hint_text    = hint_text,
                reason_short = short,
                reason_long  = _build_fallback(ctx, step.reason, ml_confidence),
                technique    = technique,
                confidence   = ml_confidence,
                fallback     = True,
            )

        prompt = f"""กระดาน Sudoku ปัจจุบัน (. = ช่องว่าง):
{_board_to_text(board)}

=== ข้อมูลสำหรับอธิบาย ===
ช่องเป้าหมาย : R{ctx['r']}C{ctx['c']}
คำตอบที่ถูก  : {ctx['digit']}
Technique     : {technique}

วิเคราะห์ช่องนี้:
- แถว {ctx['r']}         มีเลขแล้ว: {ctx['row_nums']}
- คอลัมน์ {ctx['c']}      มีเลขแล้ว: {ctx['col_nums']}
- กล่อง ({ctx['box_r']},{ctx['box_c']}) มีเลขแล้ว: {ctx['box_nums']}
- รวมตัดออก  : {ctx['all_used']}
- Candidates เหลือ: {ctx['candidates']}
- ความมั่นใจ ML: {ml_confidence:.0%}

ทำไมเริ่มช่องนี้:
{chr(10).join('- ' + w for w in ctx['why_this_cell'])}

กระดานเหลืออีก {ctx['total_empty']} ช่อง

อธิบายการคิดให้ผู้เล่นเข้าใจตามโครงสร้าง 🎯 🔍 ✅"""

        try:
            response = self._model.generate_content(prompt)
            long_exp = response.text.strip()
            fallback = False
        except Exception as e:
            print(f"⚠ Gemini error: {e}. Using fallback.")
            long_exp = _build_fallback(ctx, step.reason, ml_confidence)
            fallback = True

        return Explanation(
            hint_text    = hint_text,
            reason_short = short,
            reason_long  = long_exp,
            technique    = technique,
            confidence   = ml_confidence,
            fallback     = fallback,
        )

    def batch_explain(self, board, steps: list[SolveStep],
                      confidences: Optional[list[float]] = None) -> list[Explanation]:
        if confidences is None:
            confidences = [1.0] * len(steps)
        return [self.explain(board, step, conf)
                for step, conf in zip(steps, confidences)]



# Quick Test
if __name__ == '__main__':
    from solver import find_next_logical_step

    board = [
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

    step = find_next_logical_step(board)
    if step:
        explainer = LLMExplainer()
        exp = explainer.explain(board, step, ml_confidence=0.95)
        print(f"Hint     : {exp.hint_text}")
        print(f"Short    : {exp.reason_short}")
        print(f"Fallback : {exp.fallback}")
        print(f"\n{exp.reason_long}")