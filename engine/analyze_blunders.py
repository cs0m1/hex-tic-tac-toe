import sqlite3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import time
import concurrent.futures

from hex_env import HexEnv, BOARD_SIZE

def process_match_batch(matches_batch):
    # This function will run on multiple cores simultaneously
    conn = sqlite3.connect("../databases/ai_self_play.db")
    results = []
    
    for _, match_row in matches_batch.iterrows():
        match_id = match_row['match_id']
        
        p1 = match_row['player1_elo']
        p2 = match_row['player2_elo']
        avg_elo = (p1 + p2) / 2 if pd.notnull(p1) and pd.notnull(p2) else 1000
                
        moves_df = pd.read_sql_query(f'SELECT x, y FROM moves WHERE match_id = "{match_id}" ORDER BY move_number', conn)
        
        if len(moves_df) == 0:
            continue
            
        env = HexEnv()
        first_x = moves_df.iloc[0]['x']
        first_y = moves_df.iloc[0]['y']
        
        blunder_count = 0
        turn_start_threat = False
        
        for i, row in moves_df.iterrows():
            norm_x = int((row['x'] - first_x) + (BOARD_SIZE // 2))
            norm_y = int((row['y'] - first_y) + (BOARD_SIZE // 2))
            
            if norm_x < 0 or norm_x >= BOARD_SIZE or norm_y < 0 or norm_y >= BOARD_SIZE:
                break
                
            if env.pieces_placed_this_turn == 0:
                turn_start_threat = env.has_winning_threat(env.current_player)
                
            try:
                board, reward, done, info = env.step((norm_x, norm_y))
            except ValueError:
                break
                
            if done:
                break
                
            if env.pieces_placed_this_turn == 0 and turn_start_threat:
                blunder_count += 1
                
        results.append({
            'match_id': match_id,
            'avg_elo': avg_elo,
            'blunders': blunder_count,
            'perfect_match': blunder_count == 0
        })
        
    conn.close()
    return results

def analyze_blunders():
    print("--- 🧠 COGNITIVE BLUNDER ANALYSIS (AI SELF-PLAY) ---")
    
    conn = sqlite3.connect("../databases/ai_self_play.db")
    
    query = '''
    SELECT m.match_id, m.player1_elo, m.player2_elo
    FROM matches m
    JOIN moves v ON m.match_id = v.match_id
    WHERE m.moves_scraped = 1
    GROUP BY m.match_id
    HAVING (MAX(v.x) - MIN(v.x)) <= 33 AND (MAX(v.y) - MIN(v.y)) <= 33
    ORDER BY m.match_id
    '''
    
    matches_df = pd.read_sql_query(query, conn)
    print(f"Scanning {len(matches_df)} DB matches for human blunders using Numba Engine...")
    
    start_time = time.time()
    
    # Enable MULTI-CORE scaling! Split data into chunks for workers.
    num_cores = min(32, (os.cpu_count() or 1))
    print(f"Distributing workload across {num_cores} parallel CPU cores...")
    
    # Split dataframe into N chunks
    chunk_size = int(np.ceil(len(matches_df) / num_cores))
    chunks = [matches_df.iloc[i : i + chunk_size] for i in range(0, len(matches_df), chunk_size)]
    
    results = []
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_cores) as executor:
        future_to_chunk = {executor.submit(process_match_batch, chunk): chunk for chunk in chunks}
        
        completed = 0
        for future in concurrent.futures.as_completed(future_to_chunk):
            try:
                batch_results = future.result()
                results.extend(batch_results)
                completed += 1
                elapsed = time.time() - start_time
                print(f"Worker {completed}/{num_cores} finished! ({len(results)} total matches processed in {elapsed:.1f}s)")
            except Exception as exc:
                print(f"Batch generated an exception: {exc}")

    conn.close()
    
    df = pd.DataFrame(results)
    
    elapsed = time.time() - start_time
    print(f"\n✅ Engine Scanning Complete. Analyzed {len(df)} games in {elapsed:.1f}s")
    
    total_blunders = df['blunders'].sum()
    perfect_count = df['perfect_match'].sum()
    print(f"🔹 Total Blunders Made by AI: {total_blunders}")
    print(f"🔹 Perfect Games (0 Blunders): {perfect_count}/{len(df)} ({(perfect_count/len(df))*100:.1f}%)")
    
    os.makedirs('../charts', exist_ok=True)
    
    sns.set_theme(style="whitegrid")
    
    # 1. Perfect vs Flawed Matches Pie Chart
    plt.figure(figsize=(8, 8))
    perfect_count = df['perfect_match'].sum()
    flawed_count = len(df) - perfect_count
    plt.pie([perfect_count, flawed_count], labels=['Perfect Games (0 Blunders)', 'Flawed Games (1+ Blunders)'], 
            autopct='%1.1f%%', colors=['#2ecc71', '#e74c3c'], startangle=90)
    plt.title('How often do humans play perfectly?')
    plt.savefig('../charts/blunder_pie_chart.png')
    plt.close()
    
    # 2. ELO vs Blunders (Grouping ELO into bins)
    plt.figure(figsize=(10, 6))
    df['elo_bin'] = pd.cut(df['avg_elo'], bins=[0, 800, 1000, 1200, 1400, 1600, 3000], 
                           labels=['<800', '800-1000', '1000-1200', '1200-1400', '1400-1600', '1600+'])
    
    sns.barplot(x='elo_bin', y='blunders', hue='elo_bin', data=df, errorbar=None, palette='viridis', legend=False)
    plt.title('Average Blunders per Game by Match ELO')
    plt.xlabel('Average Match ELO')
    plt.ylabel('Average Number of Blunders')
    plt.savefig('../charts/blunder_vs_elo.png')
    plt.close()
    
    print("📈 Charts generated and saved to 'charts/':")
    print("  - blunder_pie_chart.png")
    print("  - blunder_vs_elo.png")

if __name__ == "__main__":
    analyze_blunders()