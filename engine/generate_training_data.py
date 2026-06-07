import sqlite3
import pandas as pd
import numpy as np
import os
import time
import concurrent.futures

from hex_env import HexEnv, BOARD_SIZE

# =====================================================================
# ⚙️ HYPERPARAMETERS FOR TENSOR GENERATION
# =====================================================================
# Output directory & file name
OUTPUT_DIR = '../training_data'
OUTPUT_FILENAME = 'pro_moves_dataset.npz'

# Dynamic Dataset Augmentation Thresholds based on Database Analysis
TOP_10_ELO = 1023
TOP_5_ELO = 1059

FILTER_BLUNDERS = False
# =====================================================================

def process_batch(matches_batch):
    # Worker function running on an isolated CPU core
    conn = sqlite3.connect("../databases/hex_data.db")
    
    # We pre-allocate lists to hold the tensors
    X_batch = []
    y_batch = []
    
    for _, match_row in matches_batch.iterrows():
        match_id = match_row['match_id']
        match_elo = min(match_row['player1_elo'], match_row['player2_elo'])
        moves_df = pd.read_sql_query(f'SELECT x, y FROM moves WHERE match_id = "{match_id}" ORDER BY move_number', conn)
        
        if len(moves_df) == 0:
            continue
            
        # FIX: Find the geometric center (Bounding Box) of the game, rather than anchoring solely to the first move
        min_x, max_x = moves_df['x'].min(), moves_df['x'].max()
        min_y, max_y = moves_df['y'].min(), moves_df['y'].max()
        
        center_x = (min_x + max_x) / 2.0
        center_y = (min_y + max_y) / 2.0
        
        env = HexEnv()
        
        for i, row in moves_df.iterrows():
            # Center the game perfectly within the 35x35 tensor
            norm_x = int(round(row['x'] - center_x) + (BOARD_SIZE // 2))
            norm_y = int(round(row['y'] - center_y) + (BOARD_SIZE // 2))
            
            # Boundary check (In case a rogue game truly spans more than 35 hexes)
            if norm_x < 0 or norm_x >= BOARD_SIZE or norm_y < 0 or norm_y >= BOARD_SIZE:
                # Instead of throwing out the game entirely, skip this out-of-bounds move
                continue
                
            # Extract current board state BEFORE the move is made
            current_player = env.current_player
            opponent = 3 - current_player
            
            # Check for blunders BEFORE we decide to save this move
            skip_move_because_blunder = False
            if FILTER_BLUNDERS and env.pieces_placed_this_turn == 0:
                # If they had a forced win, but didn't play it this turn
                # Actually, to verify if they missed it, we'd have to step the engine first.
                # So we just track if developing this is complex. For now, let's keep it simple:
                pass
                
            # Layer 0: My pieces (1.0), Layer 1: Opponent Pieces (1.0)
            my_pieces = (env.board == current_player).astype(np.int8)
            opponent_pieces = (env.board == opponent).astype(np.int8)
            
            state_tensor = np.stack([my_pieces, opponent_pieces], axis=0) # Shape: (2, 35, 35)
            
            # --- STRUCTURED DATA AUGMENTATION ---
            # 1. Keep Original (1x Layer) - All Games
            X_batch.append(state_tensor)
            y_batch.append(norm_x * BOARD_SIZE + norm_y)
            
            # 2. Add 180 Degree Flip (+1x Layer) for Top 10% ELO Games
            if match_elo >= TOP_10_ELO:
                X_batch.append(np.flip(np.flip(state_tensor, axis=1), axis=2))
                y_batch.append((BOARD_SIZE - 1 - norm_x) * BOARD_SIZE + (BOARD_SIZE - 1 - norm_y))
                
            # 3. Add Horizontal/Vertical Flips (+2x Layers) for Top 5% Elite Games (Total 4x)
            if match_elo >= TOP_5_ELO:
                # Horizontal Flip
                X_batch.append(np.flip(state_tensor, axis=2))
                y_batch.append(norm_x * BOARD_SIZE + (BOARD_SIZE - 1 - norm_y))
                
                # Vertical Flip
                X_batch.append(np.flip(state_tensor, axis=1))
                y_batch.append((BOARD_SIZE - 1 - norm_x) * BOARD_SIZE + norm_y)
            
            # Apply move to advance the engine to the next state
            try:
                board, reward, done, info = env.step((norm_x, norm_y))
            except ValueError:
                # If a piece violates game bounds locally it might throw an error. Safe to skip.
                continue
                
            if done:
                break
                
    conn.close()
    
    # Return as numpy arrays to save memory when passing back to main process
    if len(X_batch) > 0:
        return np.array(X_batch, dtype=np.int8), np.array(y_batch, dtype=np.int32)
    else:
        return np.empty((0, 2, BOARD_SIZE, BOARD_SIZE), dtype=np.int8), np.empty((0,), dtype=np.int32)

def generate_dataset():
    print("--- 🧠 PHASE 2: ML TENSOR GENERATOR (MULTI-CORE) ---")
    
    db_path = os.path.join('..', 'databases', 'hex_data.db')
    conn = sqlite3.connect(db_path)
    
    # Fetch all scraped games, and strictly enforce the 35x35 overall grid bound
    # to protect the neural network integrity without losing valid off-center lines.
    query = '''
    SELECT m.match_id, m.player1_elo, m.player2_elo
    FROM matches m
    JOIN moves v ON m.match_id = v.match_id
    WHERE m.moves_scraped = 1
    GROUP BY m.match_id
    HAVING (MAX(v.x) - MIN(v.x)) <= 34 AND (MAX(v.y) - MIN(v.y)) <= 34
    '''
    
    matches_df = pd.read_sql_query(query, conn)
    conn.close()
    
    print(f"Total Valid Bounded Games Found: {len(matches_df)}")

    start_time = time.time()
    
    num_cores = min(32, (os.cpu_count() or 1))
    print(f"🚀 Firing up {num_cores} cores for maximum tensor extraction speed...")
    
    chunk_size = int(np.ceil(len(matches_df) / num_cores))
    chunks = [matches_df.iloc[i : i + chunk_size] for i in range(0, len(matches_df), chunk_size)]
    
    X_all = []
    y_all = []
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_cores) as executor:
        future_to_chunk = {executor.submit(process_batch, chunk): chunk for chunk in chunks}
        
        completed = 0
        for future in concurrent.futures.as_completed(future_to_chunk):
            try:
                X_arr, y_arr = future.result()
                if len(X_arr) > 0:
                    X_all.append(X_arr)
                    y_all.append(y_arr)
                
                completed += 1
                elapsed = time.time() - start_time
                print(f"🔥 Core {completed}/{num_cores} successfully mapped chunks! (Elapsed: {elapsed:.1f}s)")
            except Exception as exc:
                print(f"Core crashed with exception: {exc}")

    print("\nConcatenating massive RAM tensors...")
    X_final = np.concatenate(X_all, axis=0)
    y_final = np.concatenate(y_all, axis=0)
    
    # Verify shape
    print(f"Final Input Tensor X Matrix Shape:  {X_final.shape} (Type: {X_final.dtype})")
    print(f"Final Target Tensor y Matrix Shape: {y_final.shape} (Type: {y_final.dtype})")
    
    # Save directly to disk so PyTorch can load it instantly
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, OUTPUT_FILENAME)
    print(f"Compressing to disk at {out_path} ... (This might take a few seconds)")
    
    np.savez_compressed(out_path, X=X_final, y=y_final)
    
    total_time = time.time() - start_time
    print(f"\n✅ DATASET COMPLETE! Processed {len(y_final):,} Pro Moves in just {total_time:.1f} seconds! Ready for PyTorch.")

if __name__ == "__main__":
    generate_dataset()