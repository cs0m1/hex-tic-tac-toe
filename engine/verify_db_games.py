import sqlite3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys

# Import our engine
from hex_env import HexEnv, BOARD_SIZE

def run_verification():
    print("--- EMPIRICAL ENGINE VALIDATION ---")
    print("Loading 'six-in-a-row' matches from database...")
    
    # Go up one directory to access databases
    conn = sqlite3.connect("databases/hex_data.db")
    
    # Query games that ended in a win, and where the board size mathematically fits in our 35x35 tensor
    query = '''
    SELECT m.match_id
    FROM matches m
    JOIN moves v ON m.match_id = v.match_id
    WHERE m.win_reason = 'six-in-a-row' AND m.moves_scraped = 1
    GROUP BY m.match_id
    HAVING (MAX(v.x) - MIN(v.x)) <= 33 AND (MAX(v.y) - MIN(v.y)) <= 33
    LIMIT 2000
    '''
    
    match_ids_df = pd.read_sql_query(query, conn)
    match_ids = match_ids_df['match_id'].tolist()
    
    print(f"Testing {len(match_ids)} eligible matches...")
    
    results = {
        "Perfect Match (Engine = DB)": 0,
        "Engine Triggered Early": 0,
        "Engine Missed Win (Never Triggered)": 0,
        "Out of Bounds Error": 0
    }
    
    for idx, match_id in enumerate(match_ids):
        if idx % 500 == 0 and idx > 0:
            print(f"Processed {idx}/{len(match_ids)}...")
            
        moves_df = pd.read_sql_query(f'SELECT x, y FROM moves WHERE match_id = "{match_id}" ORDER BY move_number', conn)
        
        if len(moves_df) == 0:
            continue
            
        env = HexEnv()
        first_x = moves_df.iloc[0]['x']
        first_y = moves_df.iloc[0]['y']
        
        engine_finish_move = -1
        
        for i, row in moves_df.iterrows():
            # Translate absolute DB coordinate to 35x35 relative coordinate
            norm_x = int((row['x'] - first_x) + (BOARD_SIZE // 2))
            norm_y = int((row['y'] - first_y) + (BOARD_SIZE // 2))
            
            if norm_x < 0 or norm_x >= BOARD_SIZE or norm_y < 0 or norm_y >= BOARD_SIZE:
                results["Out of Bounds Error"] += 1
                break
                
            try:
                board, reward, done, info = env.step((norm_x, norm_y))
            except ValueError:
                # E.g. placing on an already occupied cell (data corruption)
                break
                
            if done:
                engine_finish_move = i + 1  # 1-indexed move number
                break
                
        actual_db_moves = len(moves_df)
        
        if engine_finish_move == actual_db_moves:
            results["Perfect Match (Engine = DB)"] += 1
        elif engine_finish_move != -1 and engine_finish_move < actual_db_moves:
            results["Engine Triggered Early"] += 1
        elif engine_finish_move == -1:
            results["Engine Missed Win (Never Triggered)"] += 1

    conn.close()
    
    print("\n--- VALIDATION RESULTS ---")
    for k, v in results.items():
        print(f"{k}: {v}")
        
    # Plotting
    plt.figure(figsize=(8, 8))
    labels = [k for k, v in results.items() if v > 0]
    sizes = [v for k, v in results.items() if v > 0]
    colors = ['#2ecc71', '#e74c3c', '#e67e22', '#95a5a6']
    
    plt.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=140, colors=colors)
    plt.title('Engine Rule Verification vs Server DB')
    
    os.makedirs('../charts', exist_ok=True)
    plt.savefig('../charts/engine_db_verification.png')
    plt.close()
    print("\n✅ Chart saved to charts/engine_db_verification.png")

if __name__ == "__main__":
    run_verification()