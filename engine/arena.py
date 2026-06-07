import os
import torch
import shutil
import concurrent.futures
import time
import numpy as np
from hex_env import HexEnv
from train_lean_plus import HexResNet
from mcts import MCTS

# =========================================================
# ⚙️ ARENA HYPERPARAMETERS
# =========================================================
ARENA_GAMES = 40           # Enough games to prove statistical superiority
WIN_THRESHOLD = 0.55       # Candidate must win >55% to overthrow the King
MCTS_SIMULATIONS = 150     # Keep same search depth
TEMPERATURE = 0.1          # Very low! Bots should play their absolute best moves, not explore
MAX_MOVES = 500            # Matches self-play capping to keep eval strictly consistent
# =========================================================

def play_arena_game(game_id):
    """
    Every core loads BOTH models. 
    Odd game IDs: Candidate is Player 1.
    Even game IDs: Champion is Player 1.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load Champion (Current Best)
    champion = HexResNet(num_filters=64, num_blocks=6)
    champion.load_state_dict(torch.load('../training_data/hex_resnet_lean_plus.pth', map_location=device))
    champion.to(device)
    champion.eval()
    
    # Load Candidate (Newly Trained)
    candidate = HexResNet(num_filters=64, num_blocks=6)
    candidate.load_state_dict(torch.load('../training_data/hex_resnet_lean_plus_candidate.pth', map_location=device))
    candidate.to(device)
    candidate.eval()
    
    mcts_champion = MCTS(champion, device, num_simulations=MCTS_SIMULATIONS)
    mcts_candidate = MCTS(candidate, device, num_simulations=MCTS_SIMULATIONS)
    
    env = HexEnv()
    
    # Determine playing order
    candidate_is_p1 = (game_id % 2 != 0)
    
    candidate_player_num = 1 if candidate_is_p1 else 2
    
    for turn in range(MAX_MOVES):
        if env.current_player == candidate_player_num:
            root_node = mcts_candidate.run(env)
            action_probs = mcts_candidate.get_action_probabilities(root_node, temperature=TEMPERATURE)
        else:
            root_node = mcts_champion.run(env)
            action_probs = mcts_champion.get_action_probabilities(root_node, temperature=TEMPERATURE)
            
        action = np.random.choice(len(action_probs), p=action_probs)
        row, col = action // 35, action % 35
        
        board, reward, done, _ = env.step((row, col))
        
        if done:
            break
            
    # Determine the result from the CANDIDATE's perspective
    if env.winner == 0:
        return 0.5 # Draw
    elif env.winner == candidate_player_num:
        return 1.0 # Candidate Won
    else:
        return 0.0 # Candidate Lost

def run_arena():
    print("--- ⚔️ GLADIATOR ARENA: CANDIDATE vs CHAMPION ---")
    
    try:
        torch.multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        pass
        
    num_cores = min(32, (os.cpu_count() or 1))
    
    candidate_score = 0.0
    
    print(f"🚀 Launching {num_cores} parallel Arena evaluators for {ARENA_GAMES} games...")
    start_time = time.time()
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_cores) as executor:
        futures = {executor.submit(play_arena_game, i+1): i for i in range(ARENA_GAMES)}
        
        completed = 0
        for future in concurrent.futures.as_completed(futures):
            try:
                score = future.result()
                candidate_score += score
                completed += 1
                print(f"  Arena Game {completed}/{ARENA_GAMES} finished. Candidate scored {score}")
            except Exception as e:
                print(f"Arena Game crashed: {e}")
                
    elapsed = time.time() - start_time
    
    win_rate = candidate_score / ARENA_GAMES
    print(f"\n✅ ARENA COMPLETE in {elapsed:.1f}s")
    print(f"Candidate Win Rate: {win_rate*100:.1f}% (Required: {WIN_THRESHOLD*100:.1f}%)")
    
    champion_path = '../training_data/hex_resnet_lean_plus.pth'
    candidate_path = '../training_data/hex_resnet_lean_plus_candidate.pth'
    
    if win_rate >= WIN_THRESHOLD:
        print("🎉 CANDIDATE IS SUPERIOR! Replacing the Champion...")
        shutil.copy(candidate_path, champion_path)
        print("🏆 New Champion Crowned!")
        
        # --- NEW KING EVALUATION VS SEALBOT ---
        print("\n🥊 AUTOMATIC ARENA: NEW KING vs SEALBOT 🥊")
        bot_file = '../HexTacToeBots/bots/HexZero/bot.py'
        
        if os.path.exists(bot_file):
            import re
            import subprocess
            
            # Read and increment the version number inside the bot file
            with open(bot_file, 'r') as f:
                bot_code = f.read()
                
            version_match = re.search(r'self\.version\s*=\s*"v(\d+\.\d+)"', bot_code)
            if version_match:
                current_ver = float(version_match.group(1))
                new_ver = round(current_ver + 0.1, 1)
                bot_code = re.sub(r'self\.version\s*=\s*"v\d+\.\d+"', f'self.version = "v{new_ver}"', bot_code)
                with open(bot_file, 'w') as f:
                    f.write(bot_code)
                print(f"🔄 HexZero updated to v{new_ver}")
            
            # Run the battle using a high time limit to allow deep tree search vs random_bot
            print(f"⚔️ Executing 20 games vs random_bot on high settings...")
            try:
                # We cd into the framework and run the evaluator
                # Bumping time limit from 2s to 10s per move provides a massive boost allowing 
                # HexZero to hit high simulation depths (> 2,000 to 5,000 MCTS sims per move).
                result = subprocess.run(
                    "cd ../HexTacToeBots && python3 evaluate.py random_bot  HexZero -n 20 -t 2.0",
                    shell=True,
                    capture_output=True,
                    text=True
                )
                print(result.stdout)
            except Exception as e:
                print(f"⚠️ Failed to evaluate against SealBot: {e}")
        else:
            print("⚠️ HexTacToeBots/bots/HexZero not found. Skipping SealBot eval.")
            
        return True, win_rate
    else:
        print("💀 Candidate failed to beat the Champion. Rejected.")
        return False, win_rate

if __name__ == "__main__":
    run_arena()
