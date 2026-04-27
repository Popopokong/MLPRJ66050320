"""
=======================================================
  Sudoku Solver — Deep Learning (CNN) Approach
  Architecture: CNN + Digit Classification per Cell
=======================================================

แนวคิดหลัก:
  - แทน Sudoku board (9x9) เป็น input tensor shape (1, 9, 9, 9)
    โดย one-hot encode แต่ละ cell (0 = ช่องว่าง, 1-9 = ตัวเลข)
  - ใช้ CNN เรียนรู้ constraint ของ Sudoku (row, col, box)
  - Output: probability distribution ของตัวเลข 1-9 ต่อแต่ละ cell
  - Training data: generate ด้วย backtracking solver

Dependencies:
  pip install torch numpy pandas scikit-learn tqdm matplotlib
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from copy import deepcopy
import random
import time

# ─────────────────────────────────────────────
# 1. DATA GENERATION — Backtracking Solver
# ─────────────────────────────────────────────

def is_valid(board, row, col, num):
    """ตรวจสอบว่าใส่ตัวเลขนี้ได้ไหม"""
    if num in board[row]:
        return False
    if num in [board[r][col] for r in range(9)]:
        return False
    box_r, box_c = 3 * (row // 3), 3 * (col // 3)
    for r in range(box_r, box_r + 3):
        for c in range(box_c, box_c + 3):
            if board[r][c] == num:
                return False
    return True


def solve(board):
    """Backtracking solver — returns True ถ้าแก้ได้"""
    for row in range(9):
        for col in range(9):
            if board[row][col] == 0:
                for num in range(1, 10):
                    if is_valid(board, row, col, num):
                        board[row][col] = num
                        if solve(board):
                            return True
                        board[row][col] = 0
                return False
    return True


def generate_full_board():
    """สร้าง Sudoku board ที่สมบูรณ์แบบ random"""
    board = [[0] * 9 for _ in range(9)]
    nums = list(range(1, 10))
    for i in range(0, 9, 3):
        random.shuffle(nums)
        for r in range(3):
            for c in range(3):
                board[i + r][i + c] = nums[r * 3 + c]
    solve(board)
    return board


def create_puzzle(solution, num_clues=30):
    """ลบตัวเลขออกจาก solution เพื่อสร้าง puzzle"""
    puzzle = deepcopy(solution)
    cells = [(r, c) for r in range(9) for c in range(9)]
    random.shuffle(cells)
    remove_count = 81 - num_clues
    for r, c in cells[:remove_count]:
        puzzle[r][c] = 0
    return puzzle


def generate_dataset(n_samples=50000, clues_range=(25, 40)):
    """สร้าง dataset ของ (puzzle, solution) pairs"""
    puzzles, solutions = [], []
    for _ in range(n_samples):
        sol = generate_full_board()
        clues = random.randint(*clues_range)
        puz = create_puzzle(sol, clues)
        puzzles.append(puz)
        solutions.append(sol)
    return np.array(puzzles), np.array(solutions)


# ─────────────────────────────────────────────
# 2. PREPROCESSING — Encode board เป็น Tensor
# ─────────────────────────────────────────────

def board_to_tensor(board):
    """
    แปลง board (9x9) เป็น tensor (9, 9, 9)
    channel = one-hot encoding ของตัวเลข 1-9
    ช่องว่าง (0) = vector ศูนย์ทั้งหมด
    """
    t = np.zeros((9, 9, 9), dtype=np.float32)
    for r in range(9):
        for c in range(9):
            if board[r][c] != 0:
                t[board[r][c] - 1, r, c] = 1.0
    return t


def solution_to_label(solution):
    """แปลง solution เป็น label array (81,) ค่า 0-8"""
    return (np.array(solution).flatten() - 1).astype(np.int64)


# ─────────────────────────────────────────────
# 3. DATASET CLASS
# ─────────────────────────────────────────────

class SudokuDataset(Dataset):
    def __init__(self, puzzles, solutions):
        self.X = [board_to_tensor(p) for p in puzzles]
        self.y = [solution_to_label(s) for s in solutions]

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.X[idx]),
            torch.tensor(self.y[idx])
        )


# ─────────────────────────────────────────────
# 4. MODEL ARCHITECTURE — SudokuNet (CNN)
# ─────────────────────────────────────────────

class SudokuNet(nn.Module):
    """
    CNN ที่ออกแบบมาสำหรับ Sudoku โดยเฉพาะ

    Key Design Decisions:
    - Input: (batch, 9, 9, 9) — 9 channels, 9x9 spatial
    - Convolutional layers เรียนรู้ row/col/box patterns
    - Output: (batch, 81, 9) — softmax per cell
    - ใช้ residual connections เพื่อ gradient flow ที่ดีขึ้น
    """

    def __init__(self):
        super().__init__()

        # Encoder: เรียนรู้ spatial features
        self.encoder = nn.Sequential(
            nn.Conv2d(9, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
        )

        # Residual blocks: เรียนรู้ constraint patterns
        self.res_blocks = nn.ModuleList([
            ResidualBlock(256) for _ in range(8)
        ])

        # Decoder: ทำนายตัวเลขแต่ละ cell
        self.decoder = nn.Sequential(
            nn.Conv2d(256, 128, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(128, 9, kernel_size=1),   # 9 classes per cell
        )

    def forward(self, x):
        # x: (batch, 9, 9, 9)
        x = self.encoder(x)

        for block in self.res_blocks:
            x = block(x)

        x = self.decoder(x)
        # x: (batch, 9, 9, 9)

        # Reshape เป็น (batch, 81, 9) สำหรับ CrossEntropyLoss
        batch = x.size(0)
        x = x.permute(0, 2, 3, 1)     # (batch, 9, 9, 9_classes)
        x = x.reshape(batch, 81, 9)   # (batch, 81, 9)
        return x


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(x + self.block(x))


# ─────────────────────────────────────────────
# 5. TRAINING PIPELINE
# ─────────────────────────────────────────────

class SudokuTrainer:
    def __init__(self, model, device='cpu'):
        self.model = model.to(device)
        self.device = device
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=20)
        self.history = {'train_loss': [], 'train_acc': [], 'val_acc': []}

    def train_epoch(self, loader):
        self.model.train()
        total_loss, correct, total = 0, 0, 0

        for X, y in loader:
            X, y = X.to(self.device), y.to(self.device)

            self.optimizer.zero_grad()
            output = self.model(X)   # (batch, 81, 9)

            # Flatten สำหรับ loss
            loss = self.criterion(
                output.reshape(-1, 9),   # (batch*81, 9)
                y.reshape(-1)            # (batch*81,)
            )

            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            total_loss += loss.item()
            pred = output.argmax(dim=-1)  # (batch, 81)
            correct += (pred == y).sum().item()
            total += y.numel()

        return total_loss / len(loader), correct / total

    @torch.no_grad()
    def evaluate(self, loader):
        self.model.eval()
        correct, total = 0, 0
        full_correct = 0  # จำนวน puzzles ที่แก้ได้ครบทั้งหมด

        for X, y in loader:
            X, y = X.to(self.device), y.to(self.device)
            output = self.model(X)
            pred = output.argmax(dim=-1)   # (batch, 81)

            correct += (pred == y).sum().item()
            total += y.numel()
            # นับ puzzle ที่ถูกทุก cell
            full_correct += (pred == y).all(dim=1).sum().item()

        return correct / total, full_correct / total

    def fit(self, train_loader, val_loader, epochs=30):
        print(f"{'Epoch':>6} | {'Loss':>8} | {'Cell Acc':>10} | {'Puzzle Acc':>12} | {'LR':>10}")
        print("-" * 60)

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            loss, train_acc = self.train_epoch(train_loader)
            val_cell_acc, val_puzzle_acc = self.evaluate(val_loader)
            self.scheduler.step()

            self.history['train_loss'].append(loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_acc'].append(val_cell_acc)

            lr = self.optimizer.param_groups[0]['lr']
            elapsed = time.time() - t0
            print(
                f"{epoch:>6} | {loss:>8.4f} | {train_acc:>9.2%} | "
                f"{val_puzzle_acc:>11.2%} | {lr:>10.2e}  ({elapsed:.1f}s)"
            )

        return self.history


# ─────────────────────────────────────────────
# 6. INFERENCE — Iterative Solving Strategy
# ─────────────────────────────────────────────

class SudokuSolverInference:
    """
    Iterative solving: ทำนายซ้ำโดยเติมช่องที่มั่นใจที่สุดก่อน
    คล้ายกับ "constraint propagation" แต่ใช้ neural network
    """

    def __init__(self, model, device='cpu'):
        self.model = model.to(device)
        self.device = device
        self.model.eval()

    @torch.no_grad()
    def solve_single(self, puzzle, max_iter=30, confidence_threshold=0.5):
        """
        แก้ puzzle เดียว

        Args:
            puzzle: np.array shape (9,9), 0 = ช่องว่าง
            max_iter: จำนวน iteration สูงสุด
            confidence_threshold: confidence ขั้นต่ำในการเติมตัวเลข

        Returns:
            result: np.array shape (9,9) ที่แก้แล้ว
        """
        board = puzzle.copy().astype(float)
        original_mask = (puzzle == 0)   # ช่องที่ต้องทำนาย

        for iteration in range(max_iter):
            # เช็คว่าแก้เสร็จแล้วหรือยัง
            if board[original_mask].all():
                break

            # เตรียม input
            x = board_to_tensor(board.astype(int))
            x = torch.tensor(x).unsqueeze(0).to(self.device)

            # ทำนาย
            logits = self.model(x)            # (1, 81, 9)
            probs = torch.softmax(logits, dim=-1)  # (1, 81, 9)

            probs_np = probs.squeeze(0).cpu().numpy()   # (81, 9)
            probs_grid = probs_np.reshape(9, 9, 9)

            # เลือก cell ที่ยังว่างและมี confidence สูงที่สุด
            filled = False
            for r in range(9):
                for c in range(9):
                    if board[r][c] == 0:
                        max_conf = probs_grid[r, c].max()
                        if max_conf >= confidence_threshold:
                            pred_digit = probs_grid[r, c].argmax() + 1
                            board[r][c] = pred_digit
                            filled = True

            if not filled:
                # ถ้าไม่มีช่องไหน confident พอ ให้เติม cell ที่ดีที่สุดทีละตัว
                best_conf = 0
                best_pos = None
                best_digit = None
                for r in range(9):
                    for c in range(9):
                        if board[r][c] == 0:
                            conf = probs_grid[r, c].max()
                            if conf > best_conf:
                                best_conf = conf
                                best_pos = (r, c)
                                best_digit = probs_grid[r, c].argmax() + 1

                if best_pos:
                    board[best_pos] = best_digit

        return board.astype(int)

    def solve_batch(self, puzzles):
        """แก้หลาย puzzles พร้อมกัน"""
        return [self.solve_single(p) for p in puzzles]

    def evaluate_accuracy(self, puzzles, solutions):
        """วัด accuracy บน test set"""
        cell_correct, cell_total = 0, 0
        puzzle_correct = 0

        for puz, sol in zip(puzzles, solutions):
            result = self.solve_single(puz)
            correct_cells = (result == sol).sum()
            cell_correct += correct_cells
            cell_total += 81
            if correct_cells == 81:
                puzzle_correct += 1

        cell_acc = cell_correct / cell_total
        puzzle_acc = puzzle_correct / len(puzzles)
        print(f"Cell Accuracy:   {cell_acc:.2%}")
        print(f"Puzzle Accuracy: {puzzle_acc:.2%}")
        return cell_acc, puzzle_acc


# ─────────────────────────────────────────────
# 7. SAVE / LOAD MODEL
# ─────────────────────────────────────────────

def save_model(model, path='sudoku_model.pt'):
    torch.save({
        'model_state_dict': model.state_dict(),
        'architecture': 'SudokuNet',
    }, path)
    print(f"Model saved → {path}")


def load_model(path='sudoku_model.pt', device='cpu'):
    model = SudokuNet()
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model


# ─────────────────────────────────────────────
# 8. MAIN — ตัวอย่างการใช้งาน
# ─────────────────────────────────────────────

if __name__ == '__main__':
    DEVICE = 'mps' if torch.mps.is_available() else 'cpu'
    print(f"Using device: {DEVICE}")

    # ── Step 1: Generate Data ──────────────────
    print("\n[1/4] Generating dataset...")
    N_TRAIN = 10000   # เพิ่มเป็น 50000+ สำหรับ production
    N_VAL   = 1000

    puzzles, solutions = generate_dataset(N_TRAIN + N_VAL, clues_range=(28, 38))
    train_puz, val_puz = puzzles[:N_TRAIN], puzzles[N_TRAIN:]
    train_sol, val_sol = solutions[:N_TRAIN], solutions[N_TRAIN:]
    print(f"  Train: {len(train_puz):,} | Val: {len(val_puz):,}")

    # ── Step 2: Create DataLoaders ─────────────
    train_ds = SudokuDataset(train_puz, train_sol)
    val_ds   = SudokuDataset(val_puz, val_sol)
    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True, num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=2)

    # ── Step 3: Train ──────────────────────────
    print("\n[2/4] Building model...")
    model = SudokuNet()
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {total_params:,}")

    trainer = SudokuTrainer(model, device=DEVICE)

    print("\n[3/4] Training...")
    history = trainer.fit(train_loader, val_loader, epochs=30)

    # ── Step 4: Inference ──────────────────────
    print("\n[4/4] Evaluating with iterative solver...")
    solver = SudokuSolverInference(model, device=DEVICE)
    solver.evaluate_accuracy(val_puz[:100], val_sol[:100])

    # ── Demo: แก้ puzzle เดียว ─────────────────
    print("\n── Demo Solve ──")
    demo_puzzle = val_puz[0]
    demo_solution = val_sol[0]
    result = solver.solve_single(demo_puzzle)

    print("Puzzle:")
    print(np.where(demo_puzzle == 0, '.', demo_puzzle.astype(str)))
    print("\nModel Output:")
    print(result)
    print("\nGround Truth:")
    print(demo_solution)
    print(f"\nMatch: {'✓ Perfect' if np.array_equal(result, demo_solution) else '✗ Partial'}")

    # ── Save Model ─────────────────────────────
    save_model(model, 'sudoku_solver.pt')


# ─────────────────────────────────────────────
# TIPS สำหรับการพัฒนาต่อ
# ─────────────────────────────────────────────
#
# 1. เพิ่ม accuracy:
#    - เพิ่ม training data เป็น 500k-1M samples
#    - ใช้ Transformer architecture แทน CNN
#      (paper: "Solving Sudoku with Neural Networks" 2019)
#    - ใช้ Constraint Satisfaction + Neural Network hybrid
#
# 2. Speed optimization:
#    - TorchScript / ONNX export สำหรับ deployment
#    - Quantization (int8) ลด model size 4x
#
# 3. Harder puzzles:
#    - Train บน puzzles ที่มี clues น้อยลง (17-25)
#    - ใช้ curriculum learning: ง่าย → ยาก
#
# 4. Alternative approaches:
#    - Pointer Networks สำหรับ sequential solving
#    - Graph Neural Networks (Sudoku เป็น constraint graph)
#    - Reinforcement Learning (reward = valid board)
