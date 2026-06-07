import torch
import torch.nn as torch_nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
import time
import os
import sys

# =====================================================================
# 🧠 ALPHAZERO DUAL-HEADED RESNET ARCHITECTURE
# =====================================================================
class ResBlock(torch_nn.Module):
    def __init__(self, filters):
        super(ResBlock, self).__init__()
        self.conv1 = torch_nn.Conv2d(filters, filters, 3, padding=1, bias=False)
        self.bn1 = torch_nn.BatchNorm2d(filters)
        self.conv2 = torch_nn.Conv2d(filters, filters, 3, padding=1, bias=False)
        self.bn2 = torch_nn.BatchNorm2d(filters)

    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        out = F.relu(out)
        return out


class HexResNet(torch_nn.Module):
    def __init__(self, num_filters=64, num_blocks=6, board_size=35):
        super(HexResNet, self).__init__()
        self.board_size = board_size
        
        # 1. Input Stem
        self.conv_input = torch_nn.Conv2d(2, num_filters, 3, padding=1, bias=False)
        self.bn_input = torch_nn.BatchNorm2d(num_filters)
        
        # 2. Residual Tower
        self.res_blocks = torch_nn.ModuleList([ResBlock(num_filters) for _ in range(num_blocks)])
        
        # 3. Policy Head (Predicts the move)
        self.policy_conv = torch_nn.Conv2d(num_filters, 2, kernel_size=1, bias=False)
        self.policy_bn = torch_nn.BatchNorm2d(2)
        self.policy_fc = torch_nn.Linear(2 * board_size * board_size, board_size * board_size)
        
        # 4. Value Head (Evaluates win/loss state)
        self.value_conv = torch_nn.Conv2d(num_filters, 1, kernel_size=1, bias=False)
        self.value_bn = torch_nn.BatchNorm2d(1)
        self.value_fc1 = torch_nn.Linear(1 * board_size * board_size, 256)
        self.value_fc2 = torch_nn.Linear(256, 1)

    def forward(self, x):
        out = F.relu(self.bn_input(self.conv_input(x)))
        for block in self.res_blocks:
            out = block(out)
            
        # Policy Head
        pol = F.relu(self.policy_bn(self.policy_conv(out)))
        pol = pol.view(pol.size(0), -1) 
        policy_logits = self.policy_fc(pol)
        
        # Value Head
        val = F.relu(self.value_bn(self.value_conv(out)))
        val = val.view(val.size(0), -1)
        val = F.relu(self.value_fc1(val))
        value_out = torch.tanh(self.value_fc2(val))
        
        return policy_logits, value_out

# =====================================================================
# 🏋️ DATA LOADER & AUTO-BATCH SIZE LOGIC
# =====================================================================
class HexDataset(torch.utils.data.Dataset):
    def __init__(self, X, y, indices):
        self.X = X
        self.y = y
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        return torch.tensor(self.X[real_idx], dtype=torch.float32), torch.tensor(self.y[real_idx], dtype=torch.long)

def find_max_batch_size(model, device, start_batch=64, max_batch=2048):
    if device.type == 'cpu': return 128
    
    print(f"\n🔍 VRAM Auto-Tuner: Firing test pulses to find RTX 5060 limit...")
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    criterion = torch_nn.CrossEntropyLoss()
    
    current_batch = start_batch
    optimal_batch = start_batch
    
    while current_batch <= max_batch:
        try:
            dummy_X = torch.randn(current_batch, 2, 35, 35).to(device)
            dummy_y = torch.randint(0, 1225, (current_batch,)).to(device)
            
            optimizer.zero_grad()
            logits, _ = model(dummy_X)
            loss = criterion(logits, dummy_y)
            loss.backward()
            optimizer.step()
            
            optimal_batch = current_batch
            current_batch *= 2
            
            dummy_X, dummy_y, logits, loss = None, None, None, None
            torch.cuda.empty_cache()
        except RuntimeError as e:
            if "out of memory" in str(e):
                torch.cuda.empty_cache()
                break
            else: raise e

    # Dial back slightly to prevent fragmentation OOM during long epochs
    safe_batch = int(optimal_batch * 0.8)
    safe_batch = max(32, safe_batch - (safe_batch % 32))
    print(f"⚡ VRAM limit established! Optimal Safe Batch Size: {safe_batch}")
    return safe_batch

def load_data():
    print(f"Loading 2+ Million Tensors into RAM (Hold tight...)")
    data = np.load('../training_data/pro_moves_dataset.npz')
    X, y = data['X'], data['y']
    print(f"✅ Loaded {len(X):,} positions!")
    
    # 85/15 Train-Val split for large dataset
    split_idx = int(len(X) * 0.85)
    indices = np.random.RandomState(42).permutation(len(X))
    return X, y, indices[:split_idx], indices[split_idx:]

# =====================================================================
# 🚀 OVERNIGHT TRAINING LOOP (WITH PROGRESS BAR)
# =====================================================================
def print_progress(step, total_steps, start_time, loss, accuracy):
    """Prints a dynamic console progress bar that updates in place"""
    progress = step / total_steps
    bar_length = 30
    filled = int(bar_length * progress)
    bar = '█' * filled + '-' * (bar_length - filled)
    
    elapsed = time.time() - start_time
    # Avoid div by zero in first fraction of a second
    if progress > 0:
        eta = elapsed * (1.0 - progress) / progress
    else:
        eta = 0.0
        
    mins, secs = divmod(eta, 60)
    
    sys.stdout.write(f"\r[{bar}] {progress*100:.1f}% | Loss: {loss:.3f} | Acc: {accuracy:.3f} | ETA: {int(mins)}m {int(secs)}s")
    sys.stdout.flush()

def run_overnight_training():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🔥 Hardware Initialized: {device.type.upper()}")
    if device.type == 'cuda':
        print(f"🎮 GPU Detected: {torch.cuda.get_device_name(0)}")
    
    X, y, train_idx, val_idx = load_data()
    
    # Init the "Lean+" Model (64 Filters, 6 Blocks)
    model = HexResNet(num_filters=64, num_blocks=6).to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f"\n🛠️ INITIALIZED 'LEAN+' ARCHITECTURE (Params: {params:,})")
    
    batch_size = find_max_batch_size(model, device)
    
    train_loader = DataLoader(HexDataset(X, y, train_idx), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(HexDataset(X, y, val_idx), batch_size=batch_size*2, shuffle=False)
    
    # Scale learning rate safely with the auto-found batch size
    base_lr = max(0.0001, 0.001 * (batch_size / 256.0))
    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr)
    
    # Optional: Learning Rate Scheduler (reduces LR gracefully as it learns)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=12, eta_min=0.00001)
    
    criterion = torch_nn.CrossEntropyLoss()
    epochs = 12
    best_val_acc = 0.0
    
    os.makedirs('../training_data/checkpoints', exist_ok=True)
    
    print("\n" + "="*50)
    print(f"🚀 INITIATING DEEP SLEEP TRAINING ({epochs} Epochs)")
    print("="*50)
    
    for epoch in range(epochs):
        model.train()
        train_start = time.time()
        
        correct, total_moves = 0, 0
        running_loss = 0.0
        
        num_batches = len(train_loader)
        
        for i, (X_batch, y_batch) in enumerate(train_loader):
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            
            optimizer.zero_grad()
            policy_logits, _ = model(X_batch) 
            loss = criterion(policy_logits, y_batch)
            loss.backward()
            optimizer.step()
            
            # Metrics
            running_loss += loss.item()
            _, predicted = torch.max(policy_logits.data, 1)
            total_moves += y_batch.size(0)
            correct += (predicted == y_batch).sum().item()
            
            curr_acc = correct / total_moves
            
            # Dynamic Console Output every 50 batches
            if i % 50 == 0 or i == num_batches - 1:
                print_progress(i + 1, num_batches, train_start, loss.item(), curr_acc)
                
        scheduler.step()
        train_acc = correct / total_moves
        train_loss = running_loss / num_batches
        
        # Validation Phase
        sys.stdout.write("\r" + " "*100 + "\r") # Clear line
        print(f"🔄 Epoch {epoch+1}/{epochs} Complete! Running Validation...")
        
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                policy_logits, _ = model(X_batch)
                _, predicted = torch.max(policy_logits.data, 1)
                val_total += y_batch.size(0)
                val_correct += (predicted == y_batch).sum().item()
                
        val_acc = val_correct / val_total
        
        epoch_time = (time.time() - train_start) / 60
        print(f"📊 Summary | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f} | Time: {epoch_time:.1f} min")
        
        # Save mechanism
        save_path = '../training_data/checkpoints/gen_0.pth'
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), save_path)
            print(f"   💾 New Best! Successfully backed up to {save_path}")
        print("-" * 50)
        
    print("\n✅ OVERNIGHT TRAINING COMPLETE!")
    print(f"The ultimate 'Lean+' AlphaZero Intuition model (Gen 0) is locked and ready for self-play.")

if __name__ == "__main__":
    run_overnight_training()