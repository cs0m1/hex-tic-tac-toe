import torch
import torch.nn as torch_nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import time
import os
import matplotlib.pyplot as plt
import seaborn as sns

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
    def __init__(self, num_filters, num_blocks, board_size=35):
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
        
        # 4. Value Head (Evaluates win/loss state, included for accurate inference benchmarking)
        self.value_conv = torch_nn.Conv2d(num_filters, 1, kernel_size=1, bias=False)
        self.value_bn = torch_nn.BatchNorm2d(1)
        self.value_fc1 = torch_nn.Linear(1 * board_size * board_size, 256)
        self.value_fc2 = torch_nn.Linear(256, 1)

    def forward(self, x):
        # x shape: [Batch, 2, 35, 35]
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
# 🏋️ TRAINING & BENCHMARKING LOOP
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

def get_loaders(X, y, train_idx, val_idx, batch_size):
    """Generates precise PyTorch loaders based on the safely discovered batch size"""
    train_dataset = HexDataset(X, y, train_idx)
    val_dataset = HexDataset(X, y, val_idx)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    # Validation uses 2x batch size since it doesn't store gradients (saves VRAM)
    val_loader = DataLoader(val_dataset, batch_size=batch_size*2, shuffle=False, drop_last=False)
    return train_loader, val_loader

def find_max_batch_size(model, device, start_batch=64, max_batch=4096):
    """
    Automatically scales the batch size up until it OOMs to find the perfect utilization
    of the user's specific GPU for the currently loaded architecture.
    """
    if device.type == 'cpu':
        return 128 # CPU doesn't throw CUDA OOM, just pick a safe default
        
    print(f"   🔍 Finding optimal VRAM batch size...")
    model.train() # We must simulate training because gradients use 2x-3x more VRAM
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    criterion = torch_nn.CrossEntropyLoss()
    
    current_batch = start_batch
    optimal_batch = start_batch
    
    while current_batch <= max_batch:
        try:
            # Simulate a forward and backward pass
            dummy_X = torch.randn(current_batch, 2, 35, 35).to(device)
            dummy_y = torch.randint(0, 1225, (current_batch,)).to(device)
            
            optimizer.zero_grad()
            logits, _ = model(dummy_X)
            loss = criterion(logits, dummy_y)
            loss.backward()
            optimizer.step()
            
            # If we survived, record it and double it
            optimal_batch = current_batch
            current_batch *= 2
            
            # Clean up VRAM from the test
            dummy_X, dummy_y, logits, loss = None, None, None, None
            torch.cuda.empty_cache()
            
        except RuntimeError as e:
            if "out of memory" in str(e):
                torch.cuda.empty_cache()
                break # We hit the limit
            else:
                raise e # Real error, not VRAM related

    # Once we find the theoretical limit, dial it back slightly (0.8x) just to be absolutely safe 
    # against memory fragmentation over long epochs. Make sure it stays even though.
    safe_batch = int(optimal_batch * 0.8)
    # Fast round to nearest 32
    safe_batch = max(32, safe_batch - (safe_batch % 32))
    
    print(f"   ⚡ Optimal Safe Batch Size: {safe_batch}")
    return safe_batch

def load_data():
    print("Loading Tensor Data. This might take a second for 2+ Million games...")
    data = np.load('../training_data/pro_moves_dataset.npz')
    
    # Keep as int8 to save ~13GB of RAM! Data is casted to float32 on the fly inside Dataset.
    X = data['X'] 
    y = data['y']
    
    print(f"Loaded {len(X):,} positions into RAM!")
    
    # 80/20 Train-Val split
    split_idx = int(len(X) * 0.8)
    indices = np.random.RandomState(42).permutation(len(X))
    train_idx, val_idx = indices[:split_idx], indices[split_idx:]
    
    return X, y, train_idx, val_idx

def benchmark_inference(model, device, batch_size=8, trials=100):
    model.eval()
    dummy_input = torch.randn(batch_size, 2, 35, 35).to(device)
    
    # Warmup
    for _ in range(10):
        with torch.no_grad():
            model(dummy_input)
            
    start = time.time()
    for _ in range(trials):
        with torch.no_grad():
            model(dummy_input)
            
    # Need to torch.cuda.synchronize() if using GPU to accurately measure time
    if device.type == 'cuda':
        torch.cuda.synchronize()
        
    total_time = time.time() - start
    positions_per_sec = (batch_size * trials) / total_time
    return positions_per_sec

def run_tests():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🔥 Hardware Initialized: {device.type.upper()}")
    
    X, y, train_idx, val_idx = load_data()
    
    # Define our progressive architectural sizes
    architectures = {
        "Micro":    {"filters": 32,  "blocks": 3},   # Fast instinct, ~15x15 receptive field
        "Lean":     {"filters": 64,  "blocks": 4},   # Classic baseline, ~19x19 receptive field
        "Balanced": {"filters": 128, "blocks": 6},   # The sweet spot, ~27x27 receptive field
        "Heavy":    {"filters": 256, "blocks": 10},  # Deep positional, full 35x35+ receptive field
    }
    
    epochs = 2 # Testing benchmark epochs
    results = []
    
    # Tracking for charts
    history = {k: {'train_acc': [], 'val_acc': []} for k in architectures.keys()}
    
    for name, config in architectures.items():
        print(f"\n" + "="*50)
        print(f"🛠️ INITIALIZING {name.upper()} MODEL")
        print(f"   Filters: {config['filters']} | ResBlocks: {config['blocks']}")
        
        model = HexResNet(config['filters'], config['blocks']).to(device)
        total_params = sum(p.numel() for p in model.parameters())
        print(f"   Total Parameters: {total_params:,}")
        
        # Auto-Discover standard max batch limit for this specific model size
        safe_batch_size = find_max_batch_size(model, device)
        train_loader, val_loader = get_loaders(X, y, train_idx, val_idx, safe_batch_size)
        
        # We decouple the learning rate from the batch size to ensure learning stability.
        # Larger batches intrinsically require larger learning rates to travel the same gradient distance.
        lr = max(0.0001, 0.001 * (safe_batch_size / 256.0))
        
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        criterion = torch_nn.CrossEntropyLoss()
        
        print("Training...")
        train_start = time.time()
        for epoch in range(epochs):
            model.train()
            correct, total = 0, 0
            
            for X_batch, y_batch in train_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                
                optimizer.zero_grad()
                policy_logits, _ = model(X_batch) 
                loss = criterion(policy_logits, y_batch)
                loss.backward()
                optimizer.step()
                
                _, predicted = torch.max(policy_logits.data, 1)
                total += y_batch.size(0)
                correct += (predicted == y_batch).sum().item()
                
            train_acc = correct / total
                
            # Validation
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
            print(f"   Epoch {epoch+1}/{epochs} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")
            
            history[name]['train_acc'].append(train_acc)
            history[name]['val_acc'].append(val_acc)
            
        train_time = time.time() - train_start
        
        # Save the specific architecture variants
        os.makedirs('../training_data', exist_ok=True)
        model_path = f'../training_data/hex_resnet_{name.lower()}.pth'
        torch.save(model.state_dict(), model_path)
        
        print(f"   💾 Saved weights to {model_path} !!")
        
        print(f"Testing MCTS Inference Speed...")
        pos_sec = benchmark_inference(model, device)
        print(f"🚀 Speed: {pos_sec:,.0f} positions per second!")
        
        results.append({
            'Model': name,
            'Params': total_params,
            'Training Time (s)': train_time,
            'Val Accuracy': val_acc,
            'Inference (Pos/s)': pos_sec
        })
        
    print("\n" + "="*50)
    print("🏆 FINAL MULTI-ARCHITECTURE BENCHMARK RESULTS")
    for r in results:
        print(f"{r['Model']}: Params: {r['Params']:,} | Val Acc: {r['Val Accuracy']:.3f} | S-Play Speed: {r['Inference (Pos/s)']:,.0f} pos/s")
        
    # Generate Comparison Charts
    os.makedirs('../charts', exist_ok=True)
    sns.set_theme(style="whitegrid")
    
    # Accuracy over epochs plot
    plt.figure(figsize=(10, 6))
    for name in architectures.keys():
        plt.plot(range(1, epochs+1), history[name]['val_acc'], label=f"{name} (Val)", marker='o')
    plt.title('Validation Accuracy by Architecture (Behavioral Cloning)')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.savefig('../charts/arch_accuracy_comparison.png')
    plt.close()
    
    # Inference Speed Bar Chart
    plt.figure(figsize=(8, 6))
    models = [r['Model'] for r in results]
    speeds = [r['Inference (Pos/s)'] for r in results]
    ax = sns.barplot(x=models, y=speeds, palette='autumn')
    plt.title('MCTS Evaluation Speed by Architecture (Positions / Sec)')
    plt.ylabel('MCTS Positions Evaluated per Second')
    plt.savefig('../charts/arch_speed_comparison.png')
    plt.close()
    
    print("\n📊 Charts saved to charts/arch_accuracy_comparison.png and charts/arch_speed_comparison.png")

if __name__ == "__main__":
    run_tests()