import torch
import time
from hex_env import HexEnv
from train_architectures import HexResNet
from mcts import MCTS

def test_vram_balanced():
    print("--- 💻 GPU VRAM BENCHMARK (BALANCED MODEL) ---")
    if not torch.cuda.is_available():
        print("CUDA is not available!")
        return
        
    device = torch.device('cuda')
    
    # 1. Measure Baseline
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base_mem = torch.cuda.memory_allocated() / (1024 ** 2)
    print(f"Base Allocated VRAM: {base_mem:.2f} MB")
    
    # 2. Load Model using the exact parameters from your output
    model = HexResNet(num_filters=128, num_blocks=6)
    
    # Load the balanced weights
    model.load_state_dict(torch.load('../training_data/hex_resnet_balanced.pth', map_location=device))
    model.to(device)
    model.eval()
    
    model_mem = torch.cuda.memory_allocated() / (1024 ** 2)
    print(f"VRAM after loading Balanced Model: {model_mem:.2f} MB")
    
    # 3. Simulate 1 Move of MCTS
    print("Running MCTS Simulation to trigger PyTorch dynamic memory buffer...")
    mcts = MCTS(model, device, num_simulations=150)
    env = HexEnv()
    
    root_node = mcts.run(env)
    
    peak_mem = torch.cuda.max_memory_allocated() / (1024 ** 2)
    reserved_mem = torch.cuda.memory_reserved() / (1024 ** 2)
    
    print("\n✅ VRAM TEST COMPLETE")
    print(f"Peak VRAM used by 1 Worker: {peak_mem:.2f} MB")
    print(f"Total VRAM reserved from OS: {reserved_mem:.2f} MB")
    
    safe_workers = int((8 * 1024) / reserved_mem) # 8GB GPU constraint
    print(f"-> Theoretical Max Workers on 8GB GPU: {safe_workers}")
    print(f"-> Recommended Workers (Leaving room for OS/display): {max(1, safe_workers // 2)}")

if __name__ == "__main__":
    test_vram_balanced()