import requests
import re
import json
import sqlite3
import time
import os
import concurrent.futures
from threading import Lock

# Using a standard connection and simple context manager for concurrency safety
db_lock = Lock()

# Ensures absolute path starting from project root
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(base_dir, 'databases', 'hex_data.db')

from datetime import datetime

def get_unscraped_matches():
    conn = sqlite3.connect(DB_PATH, timeout=20)
    cursor = conn.cursor()
    cursor.execute('SELECT match_id FROM matches WHERE moves_scraped = 0 ORDER BY started_at DESC')
    matches = [row[0] for row in cursor.fetchall()]
    conn.close()
    return matches

def scrape_match(match_id, retries=3):
    url = f"https://hex-tic-tac-toe.did.science/games/{match_id}"
    headers = {
        'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36'
    }
    
    for attempt in range(retries):
        try:
            response = requests.get(url, headers=headers, timeout=15)
            if response.status_code != 200:
                # If the server throws a 500 Internal Server Error, the game is permanently corrupted on their end.
                # Don't retry, just mark it as scraped = -1 so we never try to fetch it again.
                if response.status_code == 500:
                    with db_lock:
                        conn = sqlite3.connect(DB_PATH, timeout=20)
                        cursor = conn.cursor()
                        cursor.execute('UPDATE matches SET moves_scraped = -1 WHERE match_id = ?', (match_id,))
                        conn.commit()
                        conn.close()
                    return match_id, False, f"HTTP {response.status_code} (Marked corrupted/-1)"
                    
                if attempt < retries - 1:
                    time.sleep(2)
                    continue
                return match_id, False, f"HTTP {response.status_code}"
                
            match = re.search(r'window\.__IH3T_DEHYDRATED_STATE__\s*=\s*({.*?});', response.text)
            
            if not match:
                return match_id, False, "Could not find dehydrated state"
                
            data = json.loads(match.group(1))
            
            for query in data.get('queries', []):
                if query.get('queryKey') and query['queryKey'][0] == 'finished-games' and len(query['queryKey']) == 2:
                    game_data = query['state']['data']
                    moves = game_data.get('moves', [])
                    players = {p['playerId']: p.get('elo', 0) for p in game_data.get('players', [])}
                    
                    # Process moves in memory first
                    moves_to_insert = []
                    prev_timestamp = game_data.get('startedAt', 0)
                    
                    for move in moves:
                        timestamp = move.get('timestamp', 0)
                        time_taken = max(0, timestamp - prev_timestamp) if prev_timestamp else 0
                        player_id = move.get('playerId')
                        
                        moves_to_insert.append((
                            match_id, move.get('moveNumber'), player_id, 
                            players.get(player_id, 0), move.get('x'), move.get('y'),
                            timestamp, time_taken
                        ))
                        prev_timestamp = timestamp
                    
                    # Write to DB safely with thread lock
                    with db_lock:
                        conn = sqlite3.connect(DB_PATH, timeout=20)
                        cursor = conn.cursor()
                        
                        # Create moves table just in case it doesn't exist yet on new fresh DBs
                        cursor.execute('''
                        CREATE TABLE IF NOT EXISTS moves (
                            match_id TEXT,
                            move_number INTEGER,
                            player_id TEXT,
                            player_elo INTEGER,
                            x INTEGER,
                            y INTEGER,
                            timestamp INTEGER,
                            time_taken_ms INTEGER,
                            PRIMARY KEY (match_id, move_number)
                        )
                        ''')
                        
                        if moves_to_insert:
                            cursor.executemany('''
                            INSERT OR IGNORE INTO moves (
                                match_id, move_number, player_id, player_elo, 
                                x, y, timestamp, time_taken_ms
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                            ''', moves_to_insert)
                        
                        cursor.execute('UPDATE matches SET moves_scraped = 1 WHERE match_id = ?', (match_id,))
                        conn.commit()
                        conn.close()
                        
                    return match_id, True, len(moves)
                    
            return match_id, False, "Could not find game data in queries"
            
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(2)
                continue
            return match_id, False, str(e)

def main():
    print("--- 🧠 24/7 DYNAMIC AUTO-HARVESTER (STEP 2: MOVES) ---")
    
    max_workers = 5  # 5 workers is a very safe number that won't overwhelm the backend server
    
    while True:
        try:
            print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Checking for unscraped matches...")
            matches = get_unscraped_matches()
            total = len(matches)
            
            if total == 0:
                print(f"[{datetime.now().strftime('%H:%M:%S')}] Database is fully flushed. Waiting 60 seconds for new drops...")
                time.sleep(60)
                continue
                
            print(f"[{datetime.now().strftime('%H:%M:%S')}] Found {total} matches ready to scrape.")
            print(f"Starting parallel scrape with {max_workers} worker threads...")
            
            completed = 0
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_to_match = {executor.submit(scrape_match, match_id): match_id for match_id in matches}
                
                for future in concurrent.futures.as_completed(future_to_match):
                    completed += 1
                    match_id, success, info = future.result()
                    
                    if success:
                        print(f"[{completed}/{total}] Scraped {match_id}: {info} moves saved.")
                    else:
                        print(f"[{completed}/{total}] Error on {match_id}: {info}")
                        
            print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Batch complete! Sleeping for 10 seconds before next check to ease load...")
            time.sleep(10)
            
        except KeyboardInterrupt:
            print("\nShutting down harvester gracefully...")
            break
        except Exception as e:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] 🚨 ERROR in main loop: {e}")
            print("Retrying in 30 seconds...")
            time.sleep(30)

if __name__ == "__main__":
    main()
