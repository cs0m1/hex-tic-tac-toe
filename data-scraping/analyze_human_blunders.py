import sqlite3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import time
import sys
import concurrent.futures

# We need to import HexEnv from engine/, so add it to path
app_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'engine'))
sys.path.append(app_dir)
from hex_env import HexEnv, BOARD_SIZE

def process_match_batch(matches_batch):
    conn = sqlite3.connect("../databases/hex_data.db")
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

def run_analysis():
    print("Beginning Human Blunder Scan on hex_data.db...")
    conn = sqlite3.connect("../databases/hex_data.db")
    
    # We only take a randomized sample of 5,000 matches so this script doesn't take 2 hours to run
    query = '''
    SELECT m.match_id, m.player1_elo, m.player2_elo
    FROM matches m
    JOIN moves v ON m.match_id = v.match_id
    WHERE m.moves_scraped = 1
    GROUP BY m.match_id
    HAVING (MAX(v.x) - MIN(v.x)) <= 33 AND (MAX(v.y) - MIN(v.y)) <= 33
    ORDER BY RANDOM()
    '''
    
    matches_df = pd.read_sql_query(query, conn)
    conn.close()
    
    start_time = time.time()
    num_cores = min(32, (os.cpu_count() or 1))
    print(f"Scanning {len(matches_df)} human matches across {num_cores} cores...")
    
    chunk_size = int(np.ceil(len(matches_df) / num_cores))
    chunks = [matches_df.iloc[i : i + chunk_size] for i in range(0, len(matches_df), chunk_size)]
    
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_cores) as executor:
        futures = {executor.submit(process_match_batch, chunk): chunk for chunk in chunks}
        for future in concurrent.futures.as_completed(futures):
            try:
                results.extend(future.result())
            except Exception as e:
                pass
                
    df = pd.DataFrame(results)
    
    os.makedirs('../charts', exist_ok=True)
    sns.set_theme(style="whitegrid")
    
    # 1. Pie Chart
    plt.figure(figsize=(8, 8))
    perfect_count = df['perfect_match'].sum()
    flawed_count = len(df) - perfect_count
    plt.pie([perfect_count, flawed_count], labels=['Perfect Games (0 Blunders)', 'Flawed Games (1+ Blunders)'], 
            autopct='%1.1f%%', colors=['#2ecc71', '#e74c3c'], startangle=90)
    plt.title('Human Tactical Consistency')
    plt.savefig('../charts/human_blunder_pie_chart.png', dpi=300)
    plt.close()
    
    # 2. Bar Chart
    plt.figure(figsize=(10, 6))
    df['elo_bin'] = pd.cut(df['avg_elo'], bins=[0, 800, 1000, 1200, 1400, 3000], 
                           labels=['<800', '800-1000', '1000-1200', '1200-1400', '1400+'])
    
    # Calculate means
    bin_stats = df.groupby('elo_bin', observed=False)['blunders'].mean().reset_index()
    
    ax = sns.barplot(x='elo_bin', y='blunders', data=bin_stats, palette='viridis')
    plt.title('Average Blunders per Game by Match ELO (Human Data)')
    plt.xlabel('Average Match ELO')
    plt.ylabel('Average Number of Blunders')
    
    for i, p in enumerate(ax.patches):
        ax.annotate(f"{p.get_height():.2f}", 
                   (p.get_x() + p.get_width() / 2., p.get_height()), 
                   ha='center', va='bottom', fontsize=11, xytext=(0, 5), textcoords='offset points')
                   
    plt.savefig('../charts/human_blunder_vs_elo.png', dpi=300)
    plt.close()
    
    print(f"✅ Generated Human Blunder charts in {time.time() - start_time:.1f}s")

if __name__ == "__main__":
    run_analysis()
