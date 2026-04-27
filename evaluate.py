"""


รัน: python evaluate.py

สิ่งที่ได้:
  1. Learning Curves    — loss + accuracy vs epoch
  2. Confusion Matrix   — ตัวเลข 1-9 ที่ model สับสน
  3. Accuracy by Clues  — ยิ่งน้อย clue ยิ่งยาก
  4. Per-Position Heatmap — ตำแหน่งไหนใน board ที่ model แย่ที่สุด
  5. Confidence Distribution — model มั่นใจแค่ไหน
  6. Error Analysis     — ตัวอย่าง puzzle ที่แก้ผิด

Dependencies:
  pip install torch numpy matplotlib seaborn scikit-learn tqdm
"""

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from collections import defaultdict
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Imports จากไฟล์ที่แยกแล้ว 
from ml_model import (
    SudokuNet, SudokuPredictor,
    board_to_tensor, SudokuDataset, SudokuTrainer,
    save_model, load_model
)
from solver import generate_dataset
from torch.utils.data import DataLoader

#  Style
plt.rcParams.update({
    'figure.facecolor': '#0f0f1a',
    'axes.facecolor':   '#1a1a2e',
    'axes.edgecolor':   '#2a2a4a',
    'axes.labelcolor':  '#c8c8e8',
    'xtick.color':      '#8888aa',
    'ytick.color':      '#8888aa',
    'text.color':       '#e0e0f0',
    'grid.color':       '#2a2a4a',
    'grid.alpha':       0.5,
    'font.family':      'monospace',
    'figure.dpi':       120,
})

ACCENT  = '#7c3aed'
ACCENT2 = '#06b6d4'
GREEN   = '#10b981'
WARN    = '#f59e0b'
RED     = '#f87171'
CMAP    = 'RdYlGn'


# ═══════════════════════════════════════════════════
# 1. LEARNING CURVES
# ═══════════════════════════════════════════════════

def plot_learning_curves(history: dict, save_path='plots/01_learning_curves.png'):
    """
    วาดกราฟ training loss + accuracy vs epoch
    history = {'train_loss': [...], 'train_acc': [...], 'val_acc': [...]}
    """
    epochs = range(1, len(history['train_loss']) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Learning Curves', fontsize=16, fontweight='bold', color='white', y=1.02)

    # ── Loss ──
    ax = axes[0]
    ax.plot(epochs, history['train_loss'], color=ACCENT, linewidth=2, label='Train Loss')
    ax.set_title('Training Loss', color='white')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('CrossEntropy Loss')
    ax.legend()
    ax.grid(True)
    _annotate_min(ax, epochs, history['train_loss'], color=ACCENT)

    # ── Accuracy ──
    ax = axes[1]
    ax.plot(epochs, history['train_acc'], color=ACCENT,  linewidth=2, label='Train Cell Acc')
    ax.plot(epochs, history['val_acc'],   color=ACCENT2, linewidth=2, label='Val Cell Acc',   linestyle='--')
    ax.set_title('Cell Accuracy', color='white')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Accuracy')
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0%}'))
    ax.legend()
    ax.grid(True)
    _annotate_max(ax, epochs, history['val_acc'], color=ACCENT2, label='Best Val')

    plt.tight_layout()
    _save(fig, save_path)
    print(f"  ✓ Learning curves → {save_path}")


def _annotate_min(ax, x, y, color):
    idx = np.argmin(y)
    ax.annotate(f'min={y[idx]:.4f}', xy=(x[idx], y[idx]),
                xytext=(x[idx]+0.5, y[idx]+0.05),
                color=color, fontsize=8,
                arrowprops=dict(arrowstyle='->', color=color, lw=1.2))

def _annotate_max(ax, x, y, color, label='Best'):
    idx = np.argmax(y)
    ax.annotate(f'{label}={y[idx]:.2%}', xy=(x[idx], y[idx]),
                xytext=(max(1, x[idx]-3), y[idx]-0.08),
                color=color, fontsize=8,
                arrowprops=dict(arrowstyle='->', color=color, lw=1.2))


# ═══════════════════════════════════════════════════
# 2. CONFUSION MATRIX (digit 1-9)
# ═══════════════════════════════════════════════════

def plot_confusion_matrix(model, val_puzzles, val_solutions, device,
                          save_path='plots/02_confusion_matrix.png'):
    """
    Confusion matrix แสดงว่า model สับสนระหว่างตัวเลขไหนบ้าง
    เฉพาะ cell ที่เป็นช่องว่างใน puzzle (ช่องที่ต้องทำนาย)
    """
    model.eval()
    all_preds, all_true = [], []

    with torch.no_grad():
        for puz, sol in tqdm(zip(val_puzzles, val_solutions),
                             total=len(val_puzzles), desc='  Building confusion matrix'):
            x = torch.tensor(board_to_tensor(puz)).unsqueeze(0).to(device)
            logits = model(x)                          # (1, 81, 9)
            pred = logits.argmax(dim=-1).squeeze(0).cpu().numpy()  # (81,)

            # เฉพาะ cell ที่เป็นช่องว่าง
            flat_puz = puz.flatten()
            flat_sol = sol.flatten()
            mask = flat_puz == 0

            all_preds.extend((pred[mask] + 1).tolist())   # +1 คืนเป็น 1-9
            all_true.extend(flat_sol[mask].tolist())

    all_preds = np.array(all_preds)
    all_true  = np.array(all_true)

    cm = confusion_matrix(all_true, all_preds, labels=list(range(1, 10)))
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True)  # normalize per row

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Confusion Matrix — Digit Prediction (empty cells only)',
                 fontsize=14, fontweight='bold', color='white')

    labels = [str(i) for i in range(1, 10)]

    # Raw counts
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels, ax=axes[0],
                cbar_kws={'shrink': 0.8})
    axes[0].set_title('Count', color='white')
    axes[0].set_xlabel('Predicted')
    axes[0].set_ylabel('True')

    # Normalized (%)
    sns.heatmap(cm_pct, annot=True, fmt='.1%', cmap=CMAP,
                xticklabels=labels, yticklabels=labels, ax=axes[1],
                vmin=0, vmax=1, cbar_kws={'shrink': 0.8})
    axes[1].set_title('Normalized (row %)', color='white')
    axes[1].set_xlabel('Predicted')
    axes[1].set_ylabel('True')

    # Per-class accuracy
    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    print("\n  Per-digit accuracy:")
    for d, acc in enumerate(per_class_acc, 1):
        bar = '█' * int(acc * 20)
        print(f"    Digit {d}: {bar:<20} {acc:.2%}")

    plt.tight_layout()
    _save(fig, save_path)
    print(f"  ✓ Confusion matrix → {save_path}")

    return all_preds, all_true


# ═══════════════════════════════════════════════════
# 3. ACCURACY BY NUMBER OF CLUES
# ═══════════════════════════════════════════════════

def plot_accuracy_by_clues(model, device, n_per_group=100,
                            save_path='plots/03_accuracy_by_clues.png'):
    """
    ทดสอบ model กับ puzzle ที่มี clues จำนวนต่างกัน
    เห็นชัดว่า ยิ่งน้อย clue ยิ่งยาก
    """
    clue_levels = [17, 22, 27, 32, 37, 42, 47]
    cell_accs, puzzle_accs = [], []

    predictor = SudokuPredictor(model, device=device)
    model.eval()

    for n_clues in clue_levels:
        puzzles, solutions = generate_dataset(n_per_group, clues_range=(n_clues, n_clues))
        cell_c, puz_c = 0, 0

        for puz, sol in zip(puzzles, solutions):
            result = predictor.solve(puz)
            correct = (result == sol).sum()
            cell_c += correct
            if correct == 81:
                puz_c += 1

        cell_acc   = cell_c / (n_per_group * 81)
        puzzle_acc = puz_c  / n_per_group
        cell_accs.append(cell_acc)
        puzzle_accs.append(puzzle_acc)
        print(f"  Clues={n_clues:2d} | Cell={cell_acc:.2%} | Puzzle={puzzle_acc:.2%}")

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.suptitle('Accuracy vs Number of Clues', fontsize=14, fontweight='bold', color='white')

    x = np.array(clue_levels)
    ax.plot(x, cell_accs,   'o-', color=ACCENT,  linewidth=2.5, markersize=8, label='Cell Accuracy')
    ax.plot(x, puzzle_accs, 's-', color=ACCENT2, linewidth=2.5, markersize=8, label='Puzzle Accuracy')
    ax.fill_between(x, cell_accs,   alpha=0.15, color=ACCENT)
    ax.fill_between(x, puzzle_accs, alpha=0.15, color=ACCENT2)

    ax.set_xlabel('Number of Clues (given digits)')
    ax.set_ylabel('Accuracy')
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0%}'))
    ax.set_xticks(clue_levels)
    ax.invert_xaxis()   # ซ้ายคือยาก (17 clues) → ขวาคือง่าย (47 clues)
    ax.set_xlabel('Number of Clues  ←  harder | easier  →')
    ax.legend()
    ax.grid(True)

    plt.tight_layout()
    _save(fig, save_path)
    print(f"  ✓ Accuracy by clues → {save_path}")


# ═══════════════════════════════════════════════════
# 4. PER-POSITION ERROR HEATMAP
# ═══════════════════════════════════════════════════

def plot_position_heatmap(model, val_puzzles, val_solutions, device,
                           save_path='plots/04_position_heatmap.png'):
    """
    Heatmap แสดงว่า cell ตำแหน่งไหนใน 9x9 board ที่ model ทำผิดบ่อยที่สุด
    """
    model.eval()
    error_grid  = np.zeros((9, 9))
    count_grid  = np.zeros((9, 9))

    with torch.no_grad():
        for puz, sol in tqdm(zip(val_puzzles, val_solutions),
                             total=len(val_puzzles), desc='  Position heatmap'):
            x = torch.tensor(board_to_tensor(puz)).unsqueeze(0).to(device)
            pred = model(x).argmax(dim=-1).squeeze(0).cpu().numpy().reshape(9, 9) + 1

            mask = (puz == 0)   # เฉพาะ cell ที่ต้องทำนาย
            error_grid  += mask & (pred != sol)
            count_grid  += mask

    # Error rate per position
    with np.errstate(divide='ignore', invalid='ignore'):
        error_rate = np.where(count_grid > 0, error_grid / count_grid, 0)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('Per-Position Error Analysis', fontsize=14, fontweight='bold', color='white')

    # Error rate heatmap
    ax = axes[0]
    im = ax.imshow(error_rate, cmap='RdYlGn_r', vmin=0, vmax=error_rate.max())
    plt.colorbar(im, ax=ax, shrink=0.8, label='Error Rate')
    ax.set_title('Error Rate per Cell Position', color='white')
    _draw_sudoku_lines(ax)

    for r in range(9):
        for c in range(9):
            ax.text(c, r, f'{error_rate[r,c]:.1%}', ha='center', va='center',
                    fontsize=6.5, color='white' if error_rate[r,c] > 0.1 else 'black')

    # Count heatmap (จำนวนครั้งที่ต้องทำนาย = puzzle density)
    ax = axes[1]
    im2 = ax.imshow(count_grid, cmap='Blues')
    plt.colorbar(im2, ax=ax, shrink=0.8, label='# Predictions')
    ax.set_title('Prediction Count per Position', color='white')
    _draw_sudoku_lines(ax)

    plt.tight_layout()
    _save(fig, save_path)
    print(f"  ✓ Position heatmap → {save_path}")


def _draw_sudoku_lines(ax):
    """วาดเส้นแบ่ง 3x3 box บน heatmap"""
    for i in [2.5, 5.5]:
        ax.axhline(i, color='white', linewidth=2)
        ax.axvline(i, color='white', linewidth=2)
    ax.set_xticks(range(9))
    ax.set_yticks(range(9))
    ax.set_xticklabels([f'C{i+1}' for i in range(9)], fontsize=8)
    ax.set_yticklabels([f'R{i+1}' for i in range(9)], fontsize=8)


# ═══════════════════════════════════════════════════
# 5. CONFIDENCE DISTRIBUTION
# ═══════════════════════════════════════════════════

def plot_confidence_distribution(model, val_puzzles, val_solutions, device,
                                  save_path='plots/05_confidence_dist.png'):
    """
    กระจาย confidence (max softmax prob) ของ correct vs incorrect predictions
    อยากเห็นว่า: ถ้า confidence สูง → ถูกมากขึ้นไหม?
    """
    model.eval()
    correct_confs, wrong_confs = [], []

    with torch.no_grad():
        for puz, sol in tqdm(zip(val_puzzles, val_solutions),
                             total=len(val_puzzles), desc='  Confidence distribution'):
            x = torch.tensor(board_to_tensor(puz)).unsqueeze(0).to(device)
            logits = model(x)
            probs  = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()  # (81, 9)
            pred   = probs.argmax(axis=-1) + 1   # (81,)
            conf   = probs.max(axis=-1)           # (81,)

            flat_puz = puz.flatten()
            flat_sol = sol.flatten()
            mask = flat_puz == 0

            for i in range(81):
                if not mask[i]:
                    continue
                if pred[i] == flat_sol[i]:
                    correct_confs.append(conf[i])
                else:
                    wrong_confs.append(conf[i])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Prediction Confidence Distribution', fontsize=14, fontweight='bold', color='white')

    bins = np.linspace(0, 1, 40)

    # Histogram
    ax = axes[0]
    ax.hist(correct_confs, bins=bins, alpha=0.7, color=GREEN, label=f'Correct (n={len(correct_confs):,})', density=True)
    ax.hist(wrong_confs,   bins=bins, alpha=0.7, color=RED,   label=f'Wrong   (n={len(wrong_confs):,})',   density=True)
    ax.set_title('Confidence Histogram', color='white')
    ax.set_xlabel('Max Softmax Probability (confidence)')
    ax.set_ylabel('Density')
    ax.legend()
    ax.grid(True)

    # Calibration curve: confidence bucket → actual accuracy
    ax = axes[1]
    bucket_edges = np.linspace(0, 1, 11)
    bucket_mid   = (bucket_edges[:-1] + bucket_edges[1:]) / 2
    accs = []
    all_confs = np.array(correct_confs + wrong_confs)
    all_correct = np.array([1]*len(correct_confs) + [0]*len(wrong_confs))

    for lo, hi in zip(bucket_edges[:-1], bucket_edges[1:]):
        mask = (all_confs >= lo) & (all_confs < hi)
        if mask.sum() > 0:
            accs.append(all_correct[mask].mean())
        else:
            accs.append(np.nan)

    ax.plot([0, 1], [0, 1], '--', color='gray', linewidth=1.5, label='Perfect calibration')
    ax.plot(bucket_mid, accs, 'o-', color=ACCENT2, linewidth=2.5, markersize=8, label='Model calibration')
    ax.fill_between(bucket_mid, accs, bucket_mid,
                    where=[a is not np.nan for a in accs], alpha=0.2, color=ACCENT2)
    ax.set_title('Calibration Curve', color='white')
    ax.set_xlabel('Mean Predicted Confidence')
    ax.set_ylabel('Actual Accuracy')
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(True)

    plt.tight_layout()
    _save(fig, save_path)
    print(f"  ✓ Confidence distribution → {save_path}")


# ═══════════════════════════════════════════════════
# 6. ERROR ANALYSIS — ตัวอย่าง puzzle ที่แก้ผิด
# ═══════════════════════════════════════════════════

def plot_error_examples(model, val_puzzles, val_solutions, device, n_examples=4,
                         save_path='plots/06_error_examples.png'):
    """
    แสดงตัวอย่าง puzzle ที่ model แก้ผิด
    เห็นว่า error เกิดตรงไหน และผิดอะไร
    """
    predictor = SudokuPredictor(model, device=device)
    failed = []

    for puz, sol in zip(val_puzzles, val_solutions):
        result = predictor.solve(puz)
        if not np.array_equal(result, sol):
            failed.append((puz, sol, result))
        if len(failed) >= n_examples:
            break

    if not failed:
        print("  ✓ No errors found in sample! Model is very accurate.")
        return

    fig, axes = plt.subplots(len(failed), 3, figsize=(15, 4 * len(failed)))
    if len(failed) == 1:
        axes = axes[np.newaxis, :]
    fig.suptitle('Error Analysis — Failed Puzzles', fontsize=14, fontweight='bold', color='white')

    for i, (puz, sol, result) in enumerate(failed):
        error_map = (result != sol).astype(float)
        error_map[puz != 0] = -1   # given cells

        for j, (data, title) in enumerate([
            (puz,      'Input Puzzle'),
            (result,   'Model Output'),
            (error_map,'Error Map'),
        ]):
            ax = axes[i][j]
            if j < 2:
                _draw_board(ax, data, puz, sol if j == 1 else None)
            else:
                cmap = plt.colormaps['RdYlGn_r']
                ax.imshow(data, cmap=cmap, vmin=-1, vmax=1)
                _draw_sudoku_lines(ax)
                n_err = (result[puz == 0] != sol[puz == 0]).sum()
                ax.set_title(f'{title}\n({n_err} errors)', color='white', fontsize=10)

    plt.tight_layout()
    _save(fig, save_path)
    print(f"  ✓ Error examples → {save_path}")


def _draw_board(ax, board, puzzle, solution=None):
    """วาด sudoku board ใน matplotlib axes"""
    ax.set_xlim(-0.5, 8.5)
    ax.set_ylim(-0.5, 8.5)
    ax.set_aspect('equal')
    ax.invert_yaxis()

    for r in range(9):
        for c in range(9):
            val = board[r][c]
            if val == 0:
                continue
            is_given = puzzle[r][c] != 0
            if solution is not None:
                is_wrong = (val != solution[r][c]) and not is_given
            else:
                is_wrong = False

            color = '#a78bfa' if is_given else ('#f87171' if is_wrong else '#34d399')
            ax.text(c, r, str(val), ha='center', va='center',
                    fontsize=10, fontweight='bold', color=color)

    # Grid
    for i in range(10):
        lw = 2 if i % 3 == 0 else 0.5
        color = '#7c3aed' if i % 3 == 0 else '#2a2a4a'
        ax.axhline(i - 0.5, color=color, linewidth=lw)
        ax.axvline(i - 0.5, color=color, linewidth=lw)

    ax.set_xticks([])
    ax.set_yticks([])


# ═══════════════════════════════════════════════════
# 7. SUMMARY REPORT (print)
# ═══════════════════════════════════════════════════

def print_summary(all_preds, all_true, val_puzzles, val_solutions, model, device):
    """พิมพ์ classification report ครบถ้วน"""
    print("\n" + "="*60)
    print("  EVALUATION SUMMARY")
    print("="*60)

    # sklearn classification report
    report = classification_report(
        all_true, all_preds,
        labels=list(range(1, 10)),
        target_names=[f'Digit {i}' for i in range(1, 10)]
    )
    print(report)

    # Puzzle-level accuracy
    predictor = SudokuPredictor(model, device=device)
    n_test = min(200, len(val_puzzles))
    puzzle_correct = 0
    for puz, sol in zip(val_puzzles[:n_test], val_solutions[:n_test]):
        result = predictor.solve(puz)
        if np.array_equal(result, sol):
            puzzle_correct += 1

    puzzle_acc = puzzle_correct / n_test
    print(f"  Puzzle Accuracy (n={n_test}): {puzzle_acc:.2%}")
    print(f"  ({puzzle_correct}/{n_test} puzzles solved perfectly)")
    print("="*60)


# ═══════════════════════════════════════════════════
# HELPER
# ═══════════════════════════════════════════════════

def _save(fig, path):
    import os
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
    fig.savefig(path, bbox_inches='tight', dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


# ═══════════════════════════════════════════════════
# MAIN — รันทุกอย่างในครั้งเดียว
# ═══════════════════════════════════════════════════

if __name__ == '__main__':
    import os, torch

    DEVICE = 'mps' if torch.backends.mps.is_available() else 'cpu'
    print(f"Device: {DEVICE}")
    print("="*60)

    # ── โหลด model ─────────────────────────────────
    MODEL_PATH = 'sudoku_model.pt'

    if os.path.exists(MODEL_PATH):
        print(f"Loading model from {MODEL_PATH}...")
        checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
        model = SudokuNet()
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(DEVICE)
        model.eval()
        history = checkpoint.get('history', None)
    else:
        # ถ้ายังไม่มี model ให้ train ใหม่แบบเร็ว (สำหรับทดสอบ)
        print("No saved model found. Training a quick model for demo...")
        puzzles, solutions = generate_dataset(3000, clues_range=(28, 38))
        train_puz, val_puz = puzzles[:2500], puzzles[2500:]
        train_sol, val_sol = solutions[:2500], solutions[2500:]

        train_ds = SudokuDataset(train_puz, train_sol)
        val_ds   = SudokuDataset(val_puz,   val_sol)
        train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
        val_loader   = DataLoader(val_ds,   batch_size=128)

        model   = SudokuNet()
        trainer = SudokuTrainer(model, device=DEVICE)
        history = trainer.fit(train_loader, val_loader, epochs=5)

        torch.save({
            'model_state_dict': model.state_dict(),
            'history': history,
            'architecture': 'SudokuNet',
        }, MODEL_PATH)

    # ── Generate test data ──────────────────────────
    print("\nGenerating test dataset...")
    N_TEST = 300
    val_puzzles, val_solutions = generate_dataset(N_TEST, clues_range=(28, 38))

    # ── Run all evaluations ─────────────────────────
    print("\n[1/6] Learning Curves...")
    if history:
        plot_learning_curves(history)
    else:
        print("  ⚠ No training history found. Skipping.")

    print("\n[2/6] Confusion Matrix...")
    all_preds, all_true = plot_confusion_matrix(model, val_puzzles, val_solutions, DEVICE)

    print("\n[3/6] Accuracy by Clues...")
    plot_accuracy_by_clues(model, DEVICE, n_per_group=50)

    print("\n[4/6] Position Heatmap...")
    plot_position_heatmap(model, val_puzzles, val_solutions, DEVICE)

    print("\n[5/6] Confidence Distribution...")
    plot_confidence_distribution(model, val_puzzles, val_solutions, DEVICE)

    print("\n[6/6] Error Examples...")
    plot_error_examples(model, val_puzzles, val_solutions, DEVICE)

    # ── Summary ─────────────────────────────────────
    print_summary(all_preds, all_true, val_puzzles, val_solutions, model, DEVICE)

    print("\nAll plots saved to ./plots/")
    print("Done! ✓")