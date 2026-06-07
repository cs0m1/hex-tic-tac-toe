import os
import time
import torch
import numpy as np
from hex_env import HexEnv
from train_architectures import HexResNet
from mcts import MCTS

def measure_game_lengths():
    print("--- 1. MEASURING NATURAL GAME LENGTH (Fast Policy Only) ---")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = HexResNet(num_filters=64, num_blocks=4).to(device)
    model.load_state_dict(torch.load('../training_data/hex_resnet_lean.pth', map_location=device))
    model.eval()
    
    num_games = 15
    lengths = []
    
    for i in range(num_games):
        env = HexEnv()
        mcts = MCTS(model, device, num_simulations=2) # 2 sims is basically raw policy + tiny search
        moves = 0
        while True:
            root = mcts.run(env)
            # Add some randomness so we don't play the exact same game 15 times
            action_probs = mcts.get_action_probabilities(root, temperature=1.0)
            action = np.random.choice(len(action_probs), p=action_probs)
            row, col = action // 35, action % 35
            
            _, _, done, _ = env.step((row, col))
            moves += 1
            if done or moves >= 1225:
                lengths.append(moves)
                break
                
    avg_len = np.mean(lengths)
    print(f"Simulated {num_games} fast games.")
    print(f"Average moves per game: {avg_len:.1f}")
    print(f"Max moves observed: {np.max(lengths)}")
    print(f"Min moves observed: {np.min(lengths)}")
    print(f"-> Conclusion: If MAX_MOVES=150 is lower than {max(150, int(np.max(lengths)*1.2))}, you MUST raise it!")

def measure_mcts_speed():
    print("\n--- 2. MEASURING FULL MCTS REAL-TIME SPEED (Simulations=150) ---")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = HexResNet(num_filters=64, num_blocks=4).to(device)
    model.load_state_dict(torch.load('../training_data/hex_resnet_lean.pth', map_location=device))
    model.eval()
    
    env = HexEnv()
    mcts = MCTS(model, device, num_simulations=150)
    
    moves = 0
    start = time.time()
    
    # We will only measure 10 moves closely to extrapolate the full game time
    for _ in range(10):
        root = mcts.run(env)
        action_probs = mcts.get_action_probabilities(root, temperature=0.0)
        action = np.argmax(action_probs)
        row, col = action // 35, action % 35
        env.step((row, col))
        moves += 1

    duration = time.time() - start
    sec_per_move = duration / moves
    print(f"10 MCTS moves took: {duration:.2f} seconds")
    print(f"-> Average Time per Move: {sec_per_move:.3f} seconds")
    
    # We will assume a rough average game is 250 moves for this estimation
    est_game_time = sec_per_move * 250 
    print(f"-> Estimated time for 1 FULL GAME (250 moves): {est_game_time/60:.1f} minutes")
    print(f"-> Estimated time for 100 GMS on 20 CORES: {((est_game_time * 100) / 20)/60:.1f} minutes per Generation")

if __name__ == '__main__':
    measure_game_lengths()
    measure_mcts_speed()
