"""
player_analyzer.py — Player Skill Analyzer
============================================
วิเคราะห์ฝีมือผู้เล่นจากพฤติกรรมระหว่างเล่น

❓ ทำไมไม่ใช้ ML:
  - ข้อมูลต่อ session มีแค่ ~10-30 events → น้อยเกินไปสำหรับ classifier
  - ไม่มี labeled training data ("นี่คือ Beginner" จากใคร?)
  - Rule-based scoring โปร่งใสกว่า → defend ในงานได้ง่ายกว่า
  - เป็น interpretable system ที่ดีกว่า black-box ML สำหรับ use case นี้

ถ้าอยากใช้ ML จริง: ต้องเก็บ session logs หลายร้อยคน → label → train
แต่สำหรับงานนี้ rule-based เพียงพอและ justify ได้ชัดกว่า

Scoring System:
  - Speed score    : เร็วแค่ไหน (vs. expected time per difficulty)
  - Accuracy score : ผิดกี่ครั้ง
  - Hint score     : ขอ hint กี่ครั้ง
  - Completion     : ทำเสร็จไหม

Level: Beginner | Intermediate | Advanced
"""

from __future__ import annotations
import time
from dataclasses import dataclass, field
from typing import Optional
from enum import Enum


# ─────────────────────────────────────────────
# Data Types
# ─────────────────────────────────────────────

class SkillLevel(str, Enum):
    BEGINNER     = "Beginner"
    INTERMEDIATE = "Intermediate"
    ADVANCED     = "Advanced"


@dataclass
class PlayerMove:
    """event ที่เกิดขึ้นระหว่างเล่น"""
    timestamp:  float
    move_type:  str     # 'fill' | 'erase' | 'hint' | 'mistake'
    row:        int
    col:        int
    digit:      int
    correct:    bool    # เทียบกับ solution


@dataclass
class SessionStats:
    """สรุป session เดียว"""
    duration_sec:    float
    n_moves:         int
    n_mistakes:      int
    n_hints:         int
    n_erases:        int
    completed:       bool
    n_clues:         int   # clues ใน puzzle นี้
    difficulty:      str   # 'easy' | 'medium' | 'hard'

    # Computed
    @property
    def accuracy(self) -> float:
        total = self.n_moves + self.n_mistakes
        return self.n_moves / total if total > 0 else 1.0

    @property
    def moves_per_minute(self) -> float:
        return (self.n_moves / self.duration_sec * 60) if self.duration_sec > 0 else 0.0


@dataclass
class SkillReport:
    """ผลการวิเคราะห์ทั้งหมด"""
    level:          SkillLevel
    total_score:    float          # 0-100
    speed_score:    float          # 0-100
    accuracy_score: float          # 0-100
    hint_score:     float          # 0-100
    feedback:       list[str]      # คำแนะนำเฉพาะผู้เล่น
    strengths:      list[str]
    improvements:   list[str]


# ─────────────────────────────────────────────
# Session Tracker (เก็บ events ระหว่างเล่น)
# ─────────────────────────────────────────────

class SessionTracker:
    """
    เรียก track_*() ทุกครั้งที่ผู้เล่นทำอะไร
    แล้วส่งไปให้ PlayerAnalyzer.analyze() ตอนจบ
    """

    def __init__(self, board, solution, difficulty: str = 'medium'):
        self.board      = board
        self.solution   = solution
        self.difficulty = difficulty
        self.n_clues    = sum(1 for r in board for v in r if v != 0)

        self._moves:  list[PlayerMove] = []
        self._start:  float = time.time()
        self._ended:  Optional[float] = None

    def track_fill(self, row: int, col: int, digit: int):
        """ผู้เล่นใส่ตัวเลข"""
        correct = (self.solution[row][col] == digit)
        self._moves.append(PlayerMove(
            timestamp=time.time(), move_type='fill' if correct else 'mistake',
            row=row, col=col, digit=digit, correct=correct
        ))

    def track_erase(self, row: int, col: int):
        """ผู้เล่นลบตัวเลข"""
        self._moves.append(PlayerMove(
            timestamp=time.time(), move_type='erase',
            row=row, col=col, digit=0, correct=True
        ))

    def track_hint(self, row: int, col: int, digit: int):
        """ผู้เล่นขอ hint"""
        self._moves.append(PlayerMove(
            timestamp=time.time(), move_type='hint',
            row=row, col=col, digit=digit, correct=True
        ))

    def finish(self, completed: bool = True):
        """บันทึกเวลาจบ"""
        self._ended = time.time()
        self._completed = completed

    def get_stats(self) -> SessionStats:
        end = self._ended or time.time()
        duration = end - self._start

        return SessionStats(
            duration_sec  = duration,
            n_moves       = sum(1 for m in self._moves if m.move_type == 'fill'),
            n_mistakes    = sum(1 for m in self._moves if m.move_type == 'mistake'),
            n_hints       = sum(1 for m in self._moves if m.move_type == 'hint'),
            n_erases      = sum(1 for m in self._moves if m.move_type == 'erase'),
            completed     = getattr(self, '_completed', False),
            n_clues       = self.n_clues,
            difficulty    = self.difficulty,
        )


# ─────────────────────────────────────────────
# Scoring Config (เปลี่ยนได้ตามต้องการ)
# ─────────────────────────────────────────────

# Expected time (seconds) ต่อ empty cell สำหรับแต่ละ level
EXPECTED_SEC_PER_CELL = {
    'easy':   8,    # ~8 วินาที/ช่อง สำหรับ easy
    'medium': 15,
    'hard':   30,
}

# คะแนนหักต่อ mistake / hint
PENALTY_MISTAKE = 5.0
PENALTY_HINT    = 8.0


# ─────────────────────────────────────────────
# Analyzer
# ─────────────────────────────────────────────

class PlayerAnalyzer:
    """
    Rule-based skill analyzer

    Scoring (0-100 per dimension):
      Speed    : เปรียบเทียบกับ expected_time
      Accuracy : 100 - (n_mistakes * PENALTY_MISTAKE)
      Hints    : 100 - (n_hints    * PENALTY_HINT)

    Total = weighted average
    Level:
      80+ → Advanced
      55+ → Intermediate
      <55 → Beginner
    """

    WEIGHTS = {'speed': 0.35, 'accuracy': 0.45, 'hint': 0.20}

    def analyze(self, stats: SessionStats) -> SkillReport:
        n_empty = 81 - stats.n_clues

        # ── Speed Score ──────────────────────────────
        expected_sec = EXPECTED_SEC_PER_CELL.get(stats.difficulty, 15) * n_empty
        if not stats.completed:
            speed_score = 0.0
        else:
            ratio = expected_sec / max(stats.duration_sec, 1)
            speed_score = min(100.0, ratio * 100)

        # ── Accuracy Score ───────────────────────────
        accuracy_score = max(0.0, 100.0 - stats.n_mistakes * PENALTY_MISTAKE)

        # ── Hint Score ───────────────────────────────
        hint_score = max(0.0, 100.0 - stats.n_hints * PENALTY_HINT)

        # ── Total ────────────────────────────────────
        w = self.WEIGHTS
        total = (
            w['speed']    * speed_score +
            w['accuracy'] * accuracy_score +
            w['hint']     * hint_score
        )

        # ── Level ────────────────────────────────────
        if total >= 80:
            level = SkillLevel.ADVANCED
        elif total >= 55:
            level = SkillLevel.INTERMEDIATE
        else:
            level = SkillLevel.BEGINNER

        # ── Feedback ─────────────────────────────────
        feedback, strengths, improvements = [], [], []

        # Speed
        if speed_score >= 80:
            strengths.append("คุณแก้โจทย์ได้เร็วมาก 🚀")
        elif speed_score >= 50:
            strengths.append("ความเร็วอยู่ในระดับดี")
        else:
            improvements.append("ลองฝึกแก้ puzzle ระดับง่ายก่อนเพื่อเพิ่มความเร็ว")

        # Accuracy
        if stats.n_mistakes == 0:
            strengths.append("ไม่มีข้อผิดพลาดเลย! ✨")
        elif stats.n_mistakes <= 2:
            strengths.append(f"มีข้อผิดพลาดน้อย ({stats.n_mistakes} ครั้ง)")
        else:
            improvements.append(
                f"มีข้อผิดพลาด {stats.n_mistakes} ครั้ง — ลองคิดช้า ๆ "
                "และตรวจ row/col/box ก่อนใส่ตัวเลข"
            )

        # Hints
        if stats.n_hints == 0:
            strengths.append("แก้ได้โดยไม่ขอ hint เลย 💪")
        elif stats.n_hints <= 2:
            feedback.append(f"ขอ hint {stats.n_hints} ครั้ง — ถือว่าพอดี")
        else:
            improvements.append(
                f"ขอ hint {stats.n_hints} ครั้ง — "
                "ลองฝึก technique เช่น Naked Single หรือ Hidden Single"
            )

        # Completion
        if not stats.completed:
            feedback.append("ยังแก้ไม่เสร็จ — ไม่เป็นไร ลองต่อ!")

        # Technique suggestion
        if level == SkillLevel.BEGINNER:
            feedback.append(
                "💡 เริ่มจาก Naked Single: มองหา cell ที่ใส่ได้แค่ตัวเดียว"
            )
        elif level == SkillLevel.INTERMEDIATE:
            feedback.append(
                "💡 ลองเรียน Hidden Single เพื่อก้าวไปสู่ระดับ Advanced"
            )

        return SkillReport(
            level          = level,
            total_score    = round(total, 1),
            speed_score    = round(speed_score, 1),
            accuracy_score = round(accuracy_score, 1),
            hint_score     = round(hint_score, 1),
            feedback       = feedback,
            strengths      = strengths,
            improvements   = improvements,
        )

    def format_report(self, report: SkillReport, stats: SessionStats) -> str:
        """Format report เป็น text สำหรับ print หรือ API response"""
        level_emoji = {
            SkillLevel.BEGINNER:     "🟡",
            SkillLevel.INTERMEDIATE: "🟠",
            SkillLevel.ADVANCED:     "🟢",
        }
        lines = [
            "═" * 45,
            f"  PLAYER SKILL REPORT",
            "═" * 45,
            f"  Level:    {level_emoji[report.level]} {report.level.value}",
            f"  Score:    {report.total_score:.1f} / 100",
            "─" * 45,
            f"  Speed     : {report.speed_score:.0f}/100",
            f"  Accuracy  : {report.accuracy_score:.0f}/100  ({stats.n_mistakes} mistakes)",
            f"  Hint usage: {report.hint_score:.0f}/100  ({stats.n_hints} hints)",
            f"  Time      : {stats.duration_sec/60:.1f} min",
            "─" * 45,
        ]

        if report.strengths:
            lines.append("  ✅ จุดแข็ง:")
            for s in report.strengths:
                lines.append(f"     • {s}")

        if report.improvements:
            lines.append("  📈 ควรพัฒนา:")
            for s in report.improvements:
                lines.append(f"     • {s}")

        if report.feedback:
            lines.append("  💬 เพิ่มเติม:")
            for s in report.feedback:
                lines.append(f"     {s}")

        lines.append("═" * 45)
        return "\n".join(lines)


# ─────────────────────────────────────────────
# Quick Test
# ─────────────────────────────────────────────

if __name__ == '__main__':
    # จำลอง session
    stats = SessionStats(
        duration_sec = 420,    # 7 นาที
        n_moves      = 45,
        n_mistakes   = 3,
        n_hints      = 1,
        n_erases     = 3,
        completed    = True,
        n_clues      = 30,
        difficulty   = 'medium',
    )

    analyzer = PlayerAnalyzer()
    report   = analyzer.analyze(stats)
    print(analyzer.format_report(report, stats))
