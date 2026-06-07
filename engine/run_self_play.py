import os
import torch
import numpy as np
import time
import concurrent.futures
from hex_env import HexEnv
from train_architectures import HexResNet
from mcts import MCTS

# =========================================================
# ⚙️ HYPERPARAMETERS
# =========================================================
NUM_GAMES = 100            # Total synthetic games to generate
MCTS_SIMULATIONS = 150     # Node expansions per move
MAX_MOVES = 500            # We measured ~260 max moves, giving 500 as safe headroom.
EXPLORE_MOVES = 30         # Adjusted from 15 to 30 for better exploration on large 35x35 board.
# =========================================================

def play_single_game(game_id):
    """
    This function runs completely isolated on a single CPU core.
    Every core holds its own lightweight 3.6MB Lean Model pointer on the GPU,
    avoiding all Python multi-threading GIL bottlenecks!
    """
    # 1. Initialize GPU specific to this worker thread
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 2. Load the 64-filter Lean model we just trained
    model = HexResNet(num_filters=64, num_blocks=4)
    model.load_state_dict(torch.load('../training_data/hex_resnet_lean.pth', map_location=device))
    model.to(device)
    model.eval()
    
    # 3. Setup MCTS and Environment
    mcts = MCTS(model, device, num_simulations=MCTS_SIMULATIONS)
    env = HexEnv()
    
    # Lists to store the RL training data for this game
    game_history = []
    raw_moves = [] # For DB logging
    
    start_time = time.time()
    
    for turn in range(MAX_MOVES):
        # The MCTS algorithm takes the current env, searches the future, and returns the root Node
        root_node = mcts.run(env)
        
        # Temperature Annealing: Explore early, Exploit later to prevent blunders!
        current_temp = 1.0 if turn < EXPLORE_MOVES else 0.0
        
        # Extract the probability distribution of best moves
        action_probs = mcts.get_action_probabilities(root_node, temperature=current_temp)
        
        # Save the board state as it looked BEFORE we moved
        state_tensor = mcts.to_tensor(env).squeeze(0).cpu().numpy()
        current_player = env.current_player
        
        # Store State, MCTS Target Probs, and Who is playing
        game_history.append((state_tensor, action_probs, current_player))
        
        # Sample an action directly from the MCTS probability distribution
        action = np.random.choice(len(action_probs), p=action_probs)
        row, col = action // 35, action % 35
        
        # Execute move
        board, reward, done, _ = env.step((row, col))
        raw_moves.append((current_player, row, col))
        
        if done:
            break
            
    # Calculate rewards for all historical moves
    rl_data_X = []
    rl_data_y_pol = []
    rl_data_y_val = []
    
    winner = env.winner
    
    for state, pi, player_who_moved in game_history:
        rl_data_X.append(state)
        rl_data_y_pol.append(pi)
        
        # Dynamic Rewards:
        # If someone wins, +1 for them, -1 for opponent
        # If it hits max moves (draw), penalize BOTH players with -1 to discourage time wasting!
        if winner == 0:
            v = -1.0
        elif winner == player_who_moved:
            v = 1.0
        else:
            v = -1.0
            
        rl_data_y_val.append(v)
        
    duration = time.time() - start_time
    moves_played = len(game_history)
    print(f"🎮 Worker finished Game {game_id} | Winner: P{winner} | Moves: {moves_played} | Time: {duration:.1f}s")
            
    return rl_data_X, rl_data_y_pol, rl_data_y_val, raw_moves, winner

def save_to_db(all_game_records):
    import sqlite3
    import uuid
    
    db_path = '../databases/ai_self_play.db'
    os.makedirs('../databases', exist_ok=True)
    
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    
    cur.execute('''
        CREATE TABLE IF NOT EXISTS matches (
            match_id TEXT PRIMARY KEY,
            player1_elo INTEGER,
            player2_elo INTEGER,
            winner INTEGER,
            moves_scraped INTEGER DEFAULT 1
        )
    ''')
    cur.execute('''
        CREATE TABLE IF NOT EXISTS moves (
            match_id TEXT,
            move_number INTEGER,
            player INTEGER,
            x INTEGER,
            y INTEGER,
            FOREIGN KEY(match_id) REFERENCES matches(match_id)
        )
    ''')
    
    for raw_moves, winner in all_game_records:
        if len(raw_moves) == 0:
            continue
            
        match_id = f"AI_{uuid.uuid4().hex[:8]}"
        cur.execute("INSERT INTO matches (match_id, player1_elo, player2_elo, winner, moves_scraped) VALUES (?, 1500, 1500, ?, 1)", 
                   (match_id, winner))
        
        for move_num, (player, x, y) in enumerate(raw_moves, 1):
            cur.execute("INSERT INTO moves (match_id, move_number, player, x, y) VALUES (?, ?, ?, ?, ?)",
                       (match_id, move_num, player, x, y))
                       
    conn.commit()
    conn.close()
    print(f"💾 Saved {len(all_game_records)} games physically to {db_path} for Blunder Analysis!")

def generate_self_play_data():
    print("--- ⚔️ ALPHAZERO DISTRIBUTED EXECUTOR ---")
    
    try:
        torch.multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        pass
    
    num_cores = min(32, (os.cpu_count() or 1))
    concurrent_workers = num_cores
    
    print(f"🚀 Launching {concurrent_workers} parallel MCTS self-play environments...")
    
    all_X = []
    all_y_pol = []
    all_y_val = []
    all_game_records = []
    
    start_time = time.time()
    
    # Run games in parallel
    with concurrent.futures.ProcessPoolExecutor(max_workers=concurrent_workers) as executor:
        futures = [executor.submit(play_single_game, i+1) for i in range(NUM_GAMES)]
        
        for future in concurrent.futures.as_completed(futures):
            try:
                x, y_pol, y_val, raw_moves, winner = future.result()
                all_X.extend(x)
                all_y_pol.extend(y_pol)
                all_y_val.extend(y_val)
                all_game_records.append((raw_moves, winner))
            except Exception as e:
                print(f"Game crashed: {e}")
                
    elapsed = time.time() - start_time
    total_positions = len(all_X)
    
    print(f"\n✅ GENERATION COMPLETE: Played {NUM_GAMES} games in {elapsed:.1f}s")
    print(f"   Total RL Training Positions Generated: {total_positions:,}")
    
    # Save the synthetic data to disk!
    print("💾 Saving Self-Play data for Reinforcement Learning...")
    os.makedirs('../training_data/self_play', exist_ok=True)
    
    timestamp = int(time.time())
    out_path = f'../training_data/self_play/batch_{timestamp}.npz'
    
    np.savez_compressed(
        out_path, 
        X=np.array(all_X, dtype=np.float32), 
        y_policy=np.array(all_y_pol, dtype=np.float32),
        y_value=np.array(all_y_val, dtype=np.float32)
    )
    
    print(f"Saved to: {out_path}. We can now train the bot to be smarter!")
    
    # Save the physical moves to SQLite for Blunder Analyzer script integration
    save_to_db(all_game_records)
    
    # Sleep to ensure OS flushes memory buffers before next iteration
    time.sleep(3)

def run_infinite_loop():
    """Fail-safe loop to leave running overnight for endless data generation!"""
    print(f"🌙 OVERNIGHT MODE ENGAGED. Press Ctrl+C to stop.\n")
    batch_num = 1
    while True:
        print(f"\n=====================================")
        print(f"   🔥 STARTING OVERNIGHT BATCH {batch_num}")
        print(f"=====================================")
        try:
            generate_self_play_data()
            batch_num += 1
        except KeyboardInterrupt:
            print("🛑 Manual Override Detected. Shutting down cleanly.")
            break
        except Exception as e:
            print(f"❌ FATAL ERROR IN BATCH {batch_num}: {e}")
            print("   Rebooting batch generator in 10 seconds to prevent total failure...")
            time.sleep(10)

if __name__ == "__main__":
    run_infinite_loop()
