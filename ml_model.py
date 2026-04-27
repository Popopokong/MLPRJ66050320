"""
ml_model.py — CNN Sudoku Solver Model
=======================================
หัวใจของโปรเจค 🔥

Architecture:
  Input  : (batch, 9, 9, 9)  — one-hot encoded board
  Encoder: Conv2d stack → 256 channels
  Body   : 8x Residual Blocks (เรียนรู้ row/col/box constraints)
  Decoder: 1x1 Conv → 9 classes per cell
  Output : (batch, 81, 9)  — digit probability per cell

Training:
  Loss      : CrossEntropyLoss (per cell)
  Optimizer : AdamW + CosineAnnealingLR
  Data      : 50k+ auto-generated puzzle-solution pairs

Inference Strategy (Iterative Confidence-based Filling):
  1. Forward pass → probabilities ทุก cell
  2. เติม cell ที่ confidence สูงกว่า threshold
  3. วนซ้ำจนเต็มหรือครบ max_iter

Dependencies:
  pip install torch numpy tqdm
"""

from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import time
from dataclasses import dataclass
from typing import Optional

# seed สำหรับ reproducibility
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)



# Preprocessing

def board_to_tensor(board) -> np.ndarray:
    """
    แปลง board (9x9) → tensor (9, 9, 9)
    channel k = 1 ถ้า cell มีเลข k+1, ไม่งั้น 0
    ช่องว่าง = zero vector ทุก channel
    """
    t = np.zeros((9, 9, 9), dtype=np.float32)
    for r in range(9):
        for c in range(9):
            if board[r][c] != 0:
                t[board[r][c] - 1, r, c] = 1.0
    return t


def solution_to_label(solution) -> np.ndarray:
    """แปลง solution (9x9) → label (81,) ค่า 0-8"""
    return (np.array(solution).flatten() - 1).astype(np.int64)



# Dataset


class SudokuDataset(Dataset):
    def __init__(self, puzzles: np.ndarray, solutions: np.ndarray):
        self.X = [board_to_tensor(p) for p in puzzles]
        self.y = [solution_to_label(s) for s in solutions]

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return torch.tensor(self.X[idx]), torch.tensor(self.y[idx])



# Model Architecture


class ResidualBlock(nn.Module):
    """
    Residual block เพื่อ gradient flow ที่ดีขึ้น
    และป้องกัน vanishing gradient
    """
    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(x + self.block(x))


class SudokuNet(nn.Module):
   
    def __init__(self, n_res_blocks: int = 8):
        super().__init__()
        self.n_res_blocks = n_res_blocks

        self.encoder = nn.Sequential(
            nn.Conv2d(9,   64,  kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64,  128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )

        self.res_blocks = nn.ModuleList([
            ResidualBlock(256) for _ in range(n_res_blocks)
        ])

        self.decoder = nn.Sequential(
            nn.Conv2d(256, 128, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 9,   kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 9, 9, 9)
        x = self.encoder(x)
        for block in self.res_blocks:
            x = block(x)
        x = self.decoder(x)
        # x: (B, 9, 9, 9) → reshape to (B, 81, 9)
        B = x.size(0)
        return x.permute(0, 2, 3, 1).reshape(B, 81, 9)


# ─────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────

@dataclass
class TrainConfig:
    n_train:      int   = 10_000
    n_val:        int   = 1_000
    epochs:       int   = 30
    batch_size:   int   = 256
    lr:           float = 1e-3
    weight_decay: float = 1e-4
    clues_min:    int   = 28
    clues_max:    int   = 38
    n_res_blocks: int   = 8


class SudokuTrainer:
    def __init__(self, model: SudokuNet, device: str = 'cpu'):
        self.model  = model.to(device)
        self.device = device

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.AdamW(
            model.parameters(), lr=1e-3, weight_decay=1e-4
        )
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=20
        )
        self.history: dict[str, list] = {
            'train_loss': [], 'train_acc': [], 'val_acc': []
        }

    def _train_epoch(self, loader: DataLoader) -> tuple[float, float]:
        self.model.train()
        total_loss, correct, total = 0.0, 0, 0

        for X, y in loader:
            X, y = X.to(self.device), y.to(self.device)
            self.optimizer.zero_grad()

            out  = self.model(X)                    # (B, 81, 9)
            loss = self.criterion(out.reshape(-1, 9), y.reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            total_loss += loss.item()
            correct    += (out.argmax(dim=-1) == y).sum().item()
            total      += y.numel()

        return total_loss / len(loader), correct / total

    @torch.no_grad()
    def _eval_epoch(self, loader: DataLoader) -> tuple[float, float]:
        self.model.eval()
        correct, total, puzzle_correct = 0, 0, 0

        for X, y in loader:
            X, y = X.to(self.device), y.to(self.device)
            pred = self.model(X).argmax(dim=-1)

            correct        += (pred == y).sum().item()
            total          += y.numel()
            puzzle_correct += (pred == y).all(dim=1).sum().item()

        n = len(loader.dataset)
        return correct / total, puzzle_correct / n

    def fit(self, train_loader: DataLoader, val_loader: DataLoader,
            epochs: int = 30) -> dict:
        header = f"{'Epoch':>6} | {'Loss':>8} | {'Train':>8} | {'Val':>8} | {'PuzzleAcc':>10}"
        print(header)
        print("─" * len(header))

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            loss, train_acc           = self._train_epoch(train_loader)
            val_cell_acc, puzzle_acc  = self._eval_epoch(val_loader)
            self.scheduler.step()

            self.history['train_loss'].append(loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_acc'].append(val_cell_acc)

            lr = self.optimizer.param_groups[0]['lr']
            print(
                f"{epoch:>6} | {loss:>8.4f} | {train_acc:>7.2%} | "
                f"{val_cell_acc:>7.2%} | {puzzle_acc:>9.2%}  "
                f"({time.time()-t0:.1f}s, lr={lr:.1e})"
            )

        return self.history



# Inference


@dataclass
class PredictionStep:
    """ผลลัพธ์ของการทำนายแต่ละ step"""
    row:        int
    col:        int
    digit:      int
    confidence: float          # max softmax prob
    all_probs:  np.ndarray     # (9,) probs สำหรับ digit 1-9


class SudokuPredictor:
    """
    ใช้ SudokuNet ทำนาย next step หรือแก้ puzzle ทั้งหมด

    สอง mode:
      predict_next() → แนะนำ cell เดียวที่ confident ที่สุด
      solve()        → แก้ทั้ง puzzle ด้วย iterative filling
    """

    def __init__(self, model: SudokuNet, device: str = 'cpu'):
        self.model  = model.to(device)
        self.device = device
        self.model.eval()

    @torch.no_grad()
    def _get_probs(self, board) -> np.ndarray:
        """Forward pass → probs (9, 9, 9) สำหรับทุก cell"""
        x = torch.tensor(board_to_tensor(board)).unsqueeze(0).to(self.device)
        logits = self.model(x)                              # (1, 81, 9)
        probs  = torch.softmax(logits, dim=-1)              # (1, 81, 9)
        return probs.squeeze(0).cpu().numpy().reshape(9, 9, 9)

    def predict_next(self, board) -> Optional[PredictionStep]:
        """
        แนะนำ cell เดียวที่ ML model มั่นใจที่สุด
        ใช้สำหรับ "hint" ทีละ step
        """
        probs_grid = self._get_probs(board)
        best_conf, best = 0.0, None

        for r in range(9):
            for c in range(9):
                if board[r][c] != 0:
                    continue
                conf = probs_grid[r, c].max()
                if conf > best_conf:
                    best_conf = conf
                    best = PredictionStep(
                        row=r, col=c,
                        digit=int(probs_grid[r, c].argmax()) + 1,
                        confidence=float(conf),
                        all_probs=probs_grid[r, c].copy()
                    )
        return best

    def solve(self, board, max_iter: int = 30,
              confidence_threshold: float = 0.5) -> np.ndarray:
        """
        แก้ puzzle ทั้งหมดด้วย iterative confidence-based filling
        """
        b = np.array(board, dtype=float)
        original_mask = (b == 0)

        for _ in range(max_iter):
            if b[original_mask].all():
                break

            probs_grid = self._get_probs(b.astype(int))
            filled = False

            for r in range(9):
                for c in range(9):
                    if b[r][c] != 0:
                        continue
                    conf = probs_grid[r, c].max()
                    if conf >= confidence_threshold:
                        b[r][c] = probs_grid[r, c].argmax() + 1
                        filled = True

            if not filled:
                # เติม cell ที่ดีที่สุดทีละ 1 ถ้าไม่มีที่ไหน confident พอ
                best_conf, best_pos, best_digit = 0.0, None, None
                for r in range(9):
                    for c in range(9):
                        if b[r][c] != 0:
                            continue
                        conf = probs_grid[r, c].max()
                        if conf > best_conf:
                            best_conf  = conf
                            best_pos   = (r, c)
                            best_digit = probs_grid[r, c].argmax() + 1
                if best_pos:
                    b[best_pos] = best_digit

        return b.astype(int)



# Save / Load

def save_model(model: SudokuNet, path: str = 'sudoku_model.pt',
               history: Optional[dict] = None):
    torch.save({
        'model_state_dict': model.state_dict(),
        'n_res_blocks':     model.n_res_blocks,
        'history':          history,
        'architecture':     'SudokuNet',
    }, path)
    print(f"Model saved → {path}")


def load_model(path: str = 'sudoku_model.pt',
               device: str = 'cpu') -> tuple[SudokuNet, Optional[dict]]:
    ckpt  = torch.load(path, map_location=device)
    model = SudokuNet(n_res_blocks=ckpt.get('n_res_blocks', 8))
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    return model, ckpt.get('history')



# Main (train + save)


if __name__ == '__main__':
    from solver import generate_dataset

    DEVICE = 'mps' if torch.backends.mps.is_available() else 'cpu'
    cfg = TrainConfig()

    print(f"Device: {DEVICE}")
    print(f"Config: {cfg}")

    # Generate data
    print("\nGenerating dataset...")
    puzzles, solutions = generate_dataset(
        cfg.n_train + cfg.n_val,
        clues_range=(cfg.clues_min, cfg.clues_max)
    )
    train_puz, val_puz = puzzles[:cfg.n_train], puzzles[cfg.n_train:]
    train_sol, val_sol = solutions[:cfg.n_train], solutions[cfg.n_train:]

    # DataLoaders
    train_loader = DataLoader(
        SudokuDataset(train_puz, train_sol),
        batch_size=cfg.batch_size, shuffle=True, num_workers=2
    )
    val_loader = DataLoader(
        SudokuDataset(val_puz, val_sol),
        batch_size=cfg.batch_size, shuffle=False
    )

    # Train
    model   = SudokuNet(n_res_blocks=cfg.n_res_blocks)
    params  = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {params:,}")

    trainer = SudokuTrainer(model, device=DEVICE)
    history = trainer.fit(train_loader, val_loader, epochs=cfg.epochs)

    save_model(model, 'sudoku_model.pt', history=history)
