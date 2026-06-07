import os
import glob
import torch
import numpy as np
from tqdm import tqdm
from torch.utils.data import TensorDataset, DataLoader
from train_lean_plus import HexResNet
from train_rl import AlphaZeroLoss

def recover_data():
    print("--- 🚨 RECOVERING 7 HOURS OF LEAN PLUS DATA 🚨 ---")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    npz_files = glob.glob('../training_data/self_play/*.npz')
    if not npz_files:
        print("❌ No data found.")
        return
        
    print(f"📥 Loading {len(npz_files)} batches into RAM...")
    all_X, all_pol, all_val = [], [], []
    for f in npz_files:
        data = np.load(f)
        all_X.append(data['X'])
        all_pol.append(data['y_policy'])
        all_val.append(data['y_value'])
        
    X = np.concatenate(all_X, axis=0)
    target_pol = np.concatenate(all_pol, axis=0)
    target_val = np.concatenate(all_val, axis=0)
    print(f"✅ Recovery successful! {len(X):,} total positions gathered.")
    
    # Init FRESH 6-Block model
    model = HexResNet(num_filters=64, num_blocks=6).to(device)
    print("🧠 Created empty 6-block Neural Network in memory.")
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00005, weight_decay=1e-4) # Slightly higher LR to learn fresh batch fast
    criterion = AlphaZeroLoss()
    
    dataset = TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(target_pol, dtype=torch.float32),
        torch.tensor(target_val, dtype=torch.float32)
    )
    loader = DataLoader(dataset, batch_size=256, shuffle=True)
    
    # 5 strong epochs over the entire 7 hour set.
    for epoch in range(5):
        model.train()
        total_loss = 0
        
        # Wrap loader in tqdm for beautiful ETA and speed tracking
        pbar = tqdm(loader, desc=f"Epoch {epoch+1}/5", unit="batch")
        for batch_x, batch_pol, batch_val in pbar:
            batch_x, batch_pol, batch_val = batch_x.to(device), batch_pol.to(device), batch_val.to(device)
            
            optimizer.zero_grad()
            pred_pol, pred_val = model(batch_x)
            loss, _, _ = criterion(pred_pol, pred_val, batch_pol, batch_val)
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            # Update the progress bar status text live
            pbar.set_postfix({"Loss": f"{total_loss / (pbar.n + 1):.4f}"})
            
        print(f"🏁 Epoch {epoch+1} Completed - Final Average Loss: {total_loss/len(loader):.4f}\n")
        
    out_path = '../training_data/hex_resnet_lean_plus.pth'
    torch.save(model.state_dict(), out_path)
    print(f"\n🎉 FIXED! 6-Block Model safely saved to {out_path}.")
    print("You may now run the Arena or Curriculum!")

if __name__ == "__main__":
    recover_data()