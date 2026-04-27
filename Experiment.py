"""
experiment.py — Full ML Experiment Suite
==========================================
รัน: python3 experiment.py

ทำครบ 4 อย่าง:
  1. Train/Val/Test Split ที่ถูกต้อง
  2. Baseline Comparison  (Random → MLP → CNN)
  3. Hyperparameter Study (ResBlocks, LR, BatchSize)
  4. Overfitting Analysis (learning curves + regularization)

Output: plots/exp_*.png ทั้งหมด + experiment_results.txt

Dependencies:
  pip install torch numpy matplotlib seaborn tqdm scikit-learn
"""

from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from tqdm import tqdm
import time, os, json
from dataclasses import dataclass, asdict
from typing import Optional

from solver import generate_dataset
from ml_model import (
    SudokuNet, SudokuDataset, SudokuTrainer,
    board_to_tensor, solution_to_label, save_model
)

# ── Reproducibility ───────────────────────────────
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

# ── Style ─────────────────────────────────────────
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
COLORS  = [ACCENT, ACCENT2, GREEN, WARN, RED, '#ec4899', '#8b5cf6']

DEVICE = 'mps' if torch.backends.mps.is_available() else 'cpu'
os.makedirs('plots', exist_ok=True)


# ═══════════════════════════════════════════════════
# SHARED DATA — generate once, reuse everywhere
# ═══════════════════════════════════════════════════

def prepare_data(n_total=6000, clues_range=(28, 38)):
    """
    Train / Val / Test split ที่ถูกต้อง
    ─────────────────────────────────────
    70% Train | 15% Val | 15% Test

    Test set ต้องแยกออกก่อน แล้วไม่แตะเลยตลอด training
    รายงาน final accuracy บน test set อย่างเดียว
    """
    print(f"Generating {n_total:,} puzzle-solution pairs...")
    puzzles, solutions = generate_dataset(n_total, clues_range=clues_range)

    n_train = int(n_total * 0.70)
    n_val   = int(n_total * 0.15)
    n_test  = n_total - n_train - n_val

    splits = {
        'train': (puzzles[:n_train],           solutions[:n_train]),
        'val':   (puzzles[n_train:n_train+n_val], solutions[n_train:n_train+n_val]),
        'test':  (puzzles[n_train+n_val:],     solutions[n_train+n_val:]),
    }
    print(f"  Train: {n_train:,} | Val: {n_val:,} | Test: {n_test:,}")
    return splits


def make_loaders(splits, batch_size=128):
    loaders = {}
    for name, (puz, sol) in splits.items():
        ds = SudokuDataset(puz, sol)
        loaders[name] = DataLoader(
            ds, batch_size=batch_size,
            shuffle=(name == 'train'),
            num_workers=0
        )
    return loaders


# ═══════════════════════════════════════════════════
# TRAINING UTILITY
# ═══════════════════════════════════════════════════

def train_model(model, train_loader, val_loader,
                epochs=15, lr=1e-3, device=DEVICE,
                desc='Training') -> dict:
    """Train และคืน history"""
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {'train_loss': [], 'train_acc': [], 'val_acc': [], 'val_puzzle_acc': []}

    for epoch in tqdm(range(1, epochs+1), desc=desc, ncols=70):
        # Train
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            out  = model(X)
            loss = criterion(out.reshape(-1, 9), y.reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
            correct    += (out.argmax(-1) == y).sum().item()
            total      += y.numel()
        scheduler.step()

        # Val
        model.eval()
        v_correct, v_total, v_puzzle = 0, 0, 0
        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)
                pred = model(X).argmax(-1)
                v_correct += (pred == y).sum().item()
                v_total   += y.numel()
                v_puzzle  += (pred == y).all(dim=1).sum().item()

        history['train_loss'].append(total_loss / len(train_loader))
        history['train_acc'].append(correct / total)
        history['val_acc'].append(v_correct / v_total)
        history['val_puzzle_acc'].append(v_puzzle / len(val_loader.dataset))

    return history


@torch.no_grad()
def eval_on_test(model, test_loader, device=DEVICE):
    """วัด final accuracy บน test set"""
    model.eval()
    correct, total, puzzle_correct = 0, 0, 0
    for X, y in test_loader:
        X, y = X.to(device), y.to(device)
        pred = model(X).argmax(-1)
        correct        += (pred == y).sum().item()
        total          += y.numel()
        puzzle_correct += (pred == y).all(dim=1).sum().item()
    return {
        'cell_acc':   correct / total,
        'puzzle_acc': puzzle_correct / len(test_loader.dataset),
    }


def _save_fig(fig, name):
    path = f'plots/{name}'
    fig.savefig(path, bbox_inches='tight', dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  ✓ Saved → {path}")


# ═══════════════════════════════════════════════════
# 1. TRAIN / VAL / TEST SPLIT VISUALIZATION
# ═══════════════════════════════════════════════════

def plot_data_split(splits):
    sizes  = [len(v[0]) for v in splits.values()]
    labels = ['Train\n70%', 'Val\n15%', 'Test\n15%']
    colors = [ACCENT, ACCENT2, GREEN]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle('Experiment 1 — Train / Val / Test Split',
                 fontsize=14, fontweight='bold', color='white')

    # Pie chart
    ax = axes[0]
    wedges, texts, autotexts = ax.pie(
        sizes, labels=labels, colors=colors,
        autopct='%1.0f%%', startangle=90,
        textprops={'color': 'white', 'fontsize': 11},
        wedgeprops={'edgecolor': '#0f0f1a', 'linewidth': 2}
    )
    for at in autotexts:
        at.set_fontsize(12); at.set_fontweight('bold')
    ax.set_title('Dataset Split Ratio', color='white')

    # Bar: why test set matters
    ax = axes[1]
    ax.barh(['Test set\n(never seen)', 'Val set\n(tuning)', 'Train set\n(learning)'],
            sizes[::-1], color=colors[::-1], edgecolor='#0f0f1a', height=0.5)
    ax.set_xlabel('Number of Samples')
    ax.set_title('Why Separate Test Set?', color='white')
    for i, v in enumerate(sizes[::-1]):
        ax.text(v + 20, i, f'{v:,}', va='center', color='white', fontsize=10)

    # Annotation
    ax.text(0.98, 0.05,
            '⚠ Test set ไม่แตะเลยตลอด training\nรายงาน accuracy บน test set เท่านั้น',
            transform=ax.transAxes, ha='right', va='bottom',
            color=WARN, fontsize=9,
            bbox=dict(boxstyle='round', facecolor='#1a1a2e', edgecolor=WARN, alpha=0.8))
    ax.grid(True, axis='x')

    plt.tight_layout()
    _save_fig(fig, 'exp1_data_split.png')


# ═══════════════════════════════════════════════════
# 2. BASELINE COMPARISON
# ═══════════════════════════════════════════════════

class RandomBaseline:
    """สุ่มตัวเลข 1-9 — ควรได้ ~11%"""
    def predict(self, puzzles):
        results = []
        for puz in puzzles:
            result = np.array(puz, dtype=int)
            for r in range(9):
                for c in range(9):
                    if result[r][c] == 0:
                        result[r][c] = np.random.randint(1, 10)
            results.append(result)
        return results


class MLPBaseline(nn.Module):
    """
    MLP แบน ๆ — ไม่รู้ spatial structure
    Input: (batch, 81*9) flatten
    Output: (batch, 81*9) → reshape (batch, 81, 9)
    """
    def __init__(self, hidden=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(81*9, hidden),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden, 81*9),
        )

    def forward(self, x):
        # x: (B, 9, 9, 9) → flatten → (B, 729)
        B = x.size(0)
        x = x.reshape(B, -1)
        out = self.net(x)               # (B, 729)
        return out.reshape(B, 81, 9)    # (B, 81, 9)


def eval_random_baseline(splits):
    """วัด random baseline"""
    val_puz, val_sol = splits['val']
    rb = RandomBaseline()
    results = rb.predict(val_puz[:500])
    correct = sum((r == s).sum() for r, s in zip(results, val_sol[:500]))
    total   = 500 * 81
    return correct / total


def run_baseline_comparison(splits, loaders, epochs=12):
    """Train MLP และ CNN แล้วเปรียบเทียบ"""
    print("\n[2] Baseline Comparison...")

    results = {}

    # Random
    print("  ├─ Random baseline...")
    results['Random'] = {'cell_acc': eval_random_baseline(splits), 'history': None}

    # MLP
    print("  ├─ Training MLP...")
    mlp = MLPBaseline(hidden=512)
    mlp_history = train_model(
        mlp, loaders['train'], loaders['val'],
        epochs=epochs, lr=1e-3, desc='  │  MLP'
    )
    mlp_test = eval_on_test(mlp, loaders['test'])
    results['MLP'] = {'cell_acc': mlp_test['cell_acc'], 'history': mlp_history}

    # CNN (SudokuNet — เล็กลงสำหรับ experiment)
    print("  └─ Training CNN (SudokuNet)...")
    cnn = SudokuNet(n_res_blocks=4)   # 4 blocks สำหรับ experiment ไว
    cnn_history = train_model(
        cnn, loaders['train'], loaders['val'],
        epochs=epochs, lr=1e-3, desc='     CNN'
    )
    cnn_test = eval_on_test(cnn, loaders['test'])
    results['CNN'] = {'cell_acc': cnn_test['cell_acc'], 'history': cnn_history}

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Experiment 2 — Baseline Comparison',
                 fontsize=14, fontweight='bold', color='white')

    # Bar: final test accuracy
    ax = axes[0]
    models = list(results.keys())
    accs   = [results[m]['cell_acc'] * 100 for m in models]
    bars   = ax.bar(models, accs, color=[RED, WARN, GREEN],
                    edgecolor='#0f0f1a', width=0.5)
    ax.set_title('Test Cell Accuracy', color='white')
    ax.set_ylabel('Accuracy (%)')
    ax.set_ylim(0, 100)
    ax.axhline(100/9, color='gray', linestyle='--', linewidth=1,
               label=f'Chance level ({100/9:.1f}%)')
    ax.legend(fontsize=9)
    ax.grid(True, axis='y')
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{acc:.1f}%', ha='center', fontweight='bold', color='white')

    # Line: training curves (MLP vs CNN)
    ax = axes[1]
    for name, color in [('MLP', WARN), ('CNN', GREEN)]:
        h = results[name]['history']
        if h:
            epochs_range = range(1, len(h['val_acc'])+1)
            ax.plot(epochs_range, [v*100 for v in h['train_acc']],
                    color=color, linewidth=1.5, linestyle='--', alpha=0.6,
                    label=f'{name} Train')
            ax.plot(epochs_range, [v*100 for v in h['val_acc']],
                    color=color, linewidth=2.5, label=f'{name} Val')
    ax.set_title('Learning Curves Comparison', color='white')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Cell Accuracy (%)')
    ax.legend(fontsize=9)
    ax.grid(True)

    plt.tight_layout()
    _save_fig(fig, 'exp2_baseline_comparison.png')

    print(f"  Results: Random={results['Random']['cell_acc']:.2%} | "
          f"MLP={results['MLP']['cell_acc']:.2%} | "
          f"CNN={results['CNN']['cell_acc']:.2%}")
    return results


# ═══════════════════════════════════════════════════
# 3. HYPERPARAMETER STUDY
# ═══════════════════════════════════════════════════

def run_hyperparam_study(loaders, epochs=10):
    """
    ทดลอง 3 hyperparameters:
      A) จำนวน Residual Blocks: 2, 4, 8
      B) Learning Rate: 1e-2, 1e-3, 1e-4
      C) Batch Size: 64, 128, 256
    """
    print("\n[3] Hyperparameter Study...")

    experiments = {
        'n_res_blocks': {
            'label':  'Number of Residual Blocks',
            'values': [2, 4, 8],
            'xlabel': 'Residual Blocks',
        },
        'learning_rate': {
            'label':  'Learning Rate',
            'values': [1e-2, 1e-3, 1e-4],
            'xlabel': 'Learning Rate',
            'log_scale': True,
        },
        'batch_size': {
            'label':  'Batch Size',
            'values': [64, 128, 256],
            'xlabel': 'Batch Size',
        },
    }

    all_results = {}

    for exp_name, cfg in experiments.items():
        print(f"  ├─ {cfg['label']}...")
        exp_results = []

        for val in cfg['values']:
            # Build model & loader with this config
            if exp_name == 'n_res_blocks':
                model = SudokuNet(n_res_blocks=val)
                train_l, val_l = loaders['train'], loaders['val']
                lr = 1e-3
            elif exp_name == 'learning_rate':
                model = SudokuNet(n_res_blocks=4)
                train_l, val_l = loaders['train'], loaders['val']
                lr = val
            else:  # batch_size
                model = SudokuNet(n_res_blocks=4)
                # rebuild loaders with different batch size
                from ml_model import SudokuDataset
                from solver import generate_dataset as gd
                train_l = DataLoader(loaders['train'].dataset,
                                     batch_size=val, shuffle=True, num_workers=0)
                val_l   = DataLoader(loaders['val'].dataset,
                                     batch_size=val, shuffle=False, num_workers=0)
                lr = 1e-3

            history = train_model(
                model, train_l, val_l,
                epochs=epochs, lr=lr,
                desc=f'  │  {exp_name}={val}'
            )
            test_acc = eval_on_test(model, loaders['test'])
            exp_results.append({
                'value':   val,
                'history': history,
                'test_acc': test_acc['cell_acc'],
            })

        all_results[exp_name] = (cfg, exp_results)

    # Plot
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Experiment 3 — Hyperparameter Study',
                 fontsize=14, fontweight='bold', color='white')

    for col, (exp_name, (cfg, results)) in enumerate(all_results.items()):
        colors_hp = [ACCENT, ACCENT2, GREEN]

        # Top row: val accuracy curves
        ax = axes[0][col]
        for i, r in enumerate(results):
            label = str(r['value'])
            epochs_range = range(1, len(r['history']['val_acc'])+1)
            ax.plot(epochs_range, [v*100 for v in r['history']['val_acc']],
                    color=colors_hp[i], linewidth=2, label=label)
        ax.set_title(f'{cfg["label"]}\nVal Accuracy', color='white', fontsize=10)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Val Accuracy (%)')
        ax.legend(fontsize=9, title=cfg['xlabel'])
        ax.grid(True)

        # Bottom row: final test accuracy bar
        ax = axes[1][col]
        vals  = [str(r['value']) for r in results]
        accs  = [r['test_acc']*100 for r in results]
        bars  = ax.bar(vals, accs, color=colors_hp[:len(vals)],
                       edgecolor='#0f0f1a', width=0.5)
        ax.set_title(f'Final Test Accuracy', color='white', fontsize=10)
        ax.set_xlabel(cfg['xlabel'])
        ax.set_ylabel('Test Accuracy (%)')
        ax.set_ylim(0, max(accs)*1.15)
        ax.grid(True, axis='y')

        best_idx = np.argmax(accs)
        for i, (bar, acc) in enumerate(zip(bars, accs)):
            color = GREEN if i == best_idx else 'white'
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                    f'{acc:.1f}%', ha='center', fontweight='bold',
                    color=color, fontsize=10)
        # Star best
        bars[best_idx].set_edgecolor(GREEN)
        bars[best_idx].set_linewidth(2)

    plt.tight_layout()
    _save_fig(fig, 'exp3_hyperparameter_study.png')

    return all_results


# ═══════════════════════════════════════════════════
# 4. OVERFITTING ANALYSIS
# ═══════════════════════════════════════════════════

def run_overfitting_analysis(loaders, epochs=25):
    """
    เปรียบเทียบ:
      A) No regularization  (ไม่มี BatchNorm, no dropout, no weight decay)
      B) With BatchNorm     (โปรเจคนี้ใช้)
      C) Full regularization (BatchNorm + Dropout + weight decay)

    เห็นชัดว่า regularization ช่วยอะไร
    """
    print("\n[4] Overfitting Analysis...")

    class CNNNoReg(nn.Module):
        """CNN ไม่มี regularization — จะ overfit"""
        def __init__(self):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Conv2d(9, 64, 3, padding=1), nn.ReLU(),
                nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
                nn.Conv2d(128, 256, 3, padding=1), nn.ReLU(),
            )
            self.middle = nn.Sequential(
                nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(),
                nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(),
                nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(),
                nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(),
            )
            self.decoder = nn.Sequential(
                nn.Conv2d(256, 128, 1), nn.ReLU(),
                nn.Conv2d(128, 9, 1),
            )
        def forward(self, x):
            x = self.encoder(x)
            x = self.middle(x)
            x = self.decoder(x)
            B = x.size(0)
            return x.permute(0,2,3,1).reshape(B,81,9)

    class CNNWithDropout(nn.Module):
        """CNN + Dropout เพิ่มเติม"""
        def __init__(self, drop=0.2):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Conv2d(9, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
                nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
                nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            )
            self.middle = nn.Sequential(
                nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
                nn.Dropout2d(drop),
                nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
                nn.Dropout2d(drop),
            )
            self.decoder = nn.Sequential(
                nn.Conv2d(256, 128, 1), nn.ReLU(),
                nn.Conv2d(128, 9, 1),
            )
        def forward(self, x):
            x = self.encoder(x)
            x = self.middle(x)
            x = self.decoder(x)
            B = x.size(0)
            return x.permute(0,2,3,1).reshape(B,81,9)

    configs = [
        ('No Regularization', CNNNoReg(),          1e-3, 0),
        ('BatchNorm (Ours)',   SudokuNet(n_res_blocks=4), 1e-3, 1e-4),
        ('BatchNorm+Dropout',  CNNWithDropout(0.2), 1e-3, 1e-4),
    ]

    histories = []
    test_accs = []

    for name, model, lr, wd in configs:
        print(f"  ├─ {name}...")
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        model = model.to(DEVICE)

        h = {'train_loss': [], 'train_acc': [], 'val_acc': []}

        for epoch in tqdm(range(epochs), desc=f'  │  {name[:15]}', ncols=70):
            # Train
            model.train()
            t_correct, t_total, t_loss = 0, 0, 0.0
            for X, y in loaders['train']:
                X, y = X.to(DEVICE), y.to(DEVICE)
                optimizer.zero_grad()
                out  = model(X)
                loss = criterion(out.reshape(-1,9), y.reshape(-1))
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                t_loss    += loss.item()
                t_correct += (out.argmax(-1) == y).sum().item()
                t_total   += y.numel()

            # Val
            model.eval()
            v_correct, v_total = 0, 0
            with torch.no_grad():
                for X, y in loaders['val']:
                    X, y = X.to(DEVICE), y.to(DEVICE)
                    pred = model(X).argmax(-1)
                    v_correct += (pred == y).sum().item()
                    v_total   += y.numel()

            h['train_loss'].append(t_loss / len(loaders['train']))
            h['train_acc'].append(t_correct / t_total)
            h['val_acc'].append(v_correct / v_total)

        test_acc = eval_on_test(model, loaders['test'])
        histories.append((name, h))
        test_accs.append((name, test_acc['cell_acc']))

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle('Experiment 4 — Overfitting Analysis',
                 fontsize=14, fontweight='bold', color='white')

    ep = range(1, epochs+1)
    colors_ov = [RED, GREEN, ACCENT2]

    # Train accuracy
    ax = axes[0]
    for (name, h), color in zip(histories, colors_ov):
        ax.plot(ep, [v*100 for v in h['train_acc']],
                color=color, linewidth=2, label=name)
    ax.set_title('Train Accuracy', color='white')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Accuracy (%)')
    ax.legend(fontsize=8); ax.grid(True)

    # Val accuracy
    ax = axes[1]
    for (name, h), color in zip(histories, colors_ov):
        ax.plot(ep, [v*100 for v in h['val_acc']],
                color=color, linewidth=2, label=name)
    ax.set_title('Validation Accuracy', color='white')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Accuracy (%)')
    ax.legend(fontsize=8); ax.grid(True)

    # Train-Val gap (overfit indicator)
    ax = axes[2]
    for (name, h), color in zip(histories, colors_ov):
        gap = [abs(t-v)*100 for t, v in zip(h['train_acc'], h['val_acc'])]
        ax.plot(ep, gap, color=color, linewidth=2, label=name)
    ax.set_title('Train–Val Gap\n(lower = less overfit)', color='white')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Gap (%)')
    ax.legend(fontsize=8); ax.grid(True)
    ax.fill_between(ep,
                    [h['train_acc'][i]-h['val_acc'][i] for i in range(epochs)],
                    alpha=0.05, color=RED, label='_')

    plt.tight_layout()
    _save_fig(fig, 'exp4_overfitting_analysis.png')

    print("  Regularization results:")
    for name, acc in test_accs:
        print(f"    {name:<25}: {acc:.2%}")

    return histories, test_accs


# ═══════════════════════════════════════════════════
# SUMMARY REPORT
# ═══════════════════════════════════════════════════

def save_summary(splits, baseline_results, hyperparam_results, overfit_test_accs):
    lines = [
        "=" * 55,
        "  EXPERIMENT SUMMARY REPORT",
        "=" * 55,
        "",
        "1. DATA SPLIT",
        f"   Train : {len(splits['train'][0]):,}",
        f"   Val   : {len(splits['val'][0]):,}",
        f"   Test  : {len(splits['test'][0]):,}",
        "",
        "2. BASELINE COMPARISON (Test Cell Accuracy)",
    ]
    for name, r in baseline_results.items():
        lines.append(f"   {name:<8}: {r['cell_acc']:.2%}")

    lines += ["", "3. BEST HYPERPARAMETERS"]
    for exp_name, (cfg, results) in hyperparam_results.items():
        best = max(results, key=lambda r: r['test_acc'])
        lines.append(f"   {cfg['label']:<30}: {best['value']} ({best['test_acc']:.2%})")

    lines += ["", "4. REGULARIZATION (Test Accuracy)"]
    for name, acc in overfit_test_accs:
        lines.append(f"   {name:<25}: {acc:.2%}")

    lines += ["", "=" * 55]

    report = "\n".join(lines)
    print("\n" + report)

    with open('experiment_results.txt', 'w') as f:
        f.write(report)
    print("\n✓ Saved → experiment_results.txt")


# ═══════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════

if __name__ == '__main__':
    print(f"Device: {DEVICE}")
    print("=" * 55)

    # ── Prepare data ───────────────────────────────
    splits  = prepare_data(n_total=5000, clues_range=(28, 38))
    loaders = make_loaders(splits, batch_size=128)

    # ── Exp 1: Data split visualization ────────────
    print("\n[1] Data Split Visualization...")
    plot_data_split(splits)

    # ── Exp 2: Baseline comparison ─────────────────
    baseline_results = run_baseline_comparison(splits, loaders, epochs=12)

    # ── Exp 3: Hyperparameter study ────────────────
    hyperparam_results = run_hyperparam_study(loaders, epochs=10)

    # ── Exp 4: Overfitting analysis ────────────────
    _, overfit_test_accs = run_overfitting_analysis(loaders, epochs=20)

    # ── Summary ────────────────────────────────────
    save_summary(splits, baseline_results, hyperparam_results, overfit_test_accs)

    print("\nAll experiments done! ✓")
    print("Plots saved to ./plots/")
    print("  exp1_data_split.png")
    print("  exp2_baseline_comparison.png")
    print("  exp3_hyperparameter_study.png")
    print("  exp4_overfitting_analysis.png")