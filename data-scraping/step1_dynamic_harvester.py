import requests
import re
import json
import sqlite3
import time
import os
import concurrent.futures
from datetime import datetime

# Ensures absolute path starting from project root
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(base_dir, 'databases', 'hex_data.db')

def get_db_connection():
    return sqlite3.connect(DB_PATH, timeout=20)

def init_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute('''
        CREATE TABLE IF NOT EXISTS matches (
            match_id TEXT PRIMARY KEY,
            started_at TEXT,
            finished_at TEXT,
            player1_id TEXT,
            player1_displayName TEXT,
            player1_elo INTEGER,
            player1_eloChange INTEGER,
            player2_id TEXT,
            player2_displayName TEXT,
            player2_elo INTEGER,
            player2_eloChange INTEGER,
            move_count INTEGER,
            winning_player_id TEXT,
            duration_ms INTEGER,
            win_reason TEXT,
            moves_scraped INTEGER DEFAULT 0
        )
        ''')
        conn.commit()

def save_matches_to_db_bulk(all_games):
    if not all_games:
        return 0
        
    inserts = []
    for game in all_games:
        players = game.get('players', [])
        p1 = players[0] if len(players) > 0 else {}
        p2 = players[1] if len(players) > 1 else {}
        game_result = game.get('gameResult', {})
        
        inserts.append((
            game.get('id'), game.get('startedAt'), game.get('finishedAt'),
            p1.get('playerId'), p1.get('displayName'), p1.get('elo'), p1.get('eloChange'),
            p2.get('playerId'), p2.get('displayName'), p2.get('elo'), p2.get('eloChange'),
            game.get('moveCount'), game_result.get('winningPlayerId'), 
            game_result.get('durationMs'), game_result.get('reason'), 0
        ))
    
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.executemany('''
        INSERT OR IGNORE INTO matches (
            match_id, started_at, finished_at, 
            player1_id, player1_displayName, player1_elo, player1_eloChange,
            player2_id, player2_displayName, player2_elo, player2_eloChange,
            move_count, winning_player_id, duration_ms, win_reason, moves_scraped
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', inserts)
        count = cursor.rowcount
        conn.commit()
    return count

def fetch_page_data(page_num, retries=3):
    url = f"https://hex-tic-tac-toe.did.science/games?page={page_num}"
    
    for attempt in range(retries):
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
            }
            response = requests.get(url, headers=headers, timeout=15)
            
            if response.status_code != 200:
                time.sleep(2)
                continue
                
            match = re.search(r'window\.__IH3T_DEHYDRATED_STATE__\s*=\s*({.*?});', response.text)
            if not match:
                if "Could not load finished games" in response.text:
                    return page_num, None, "Limit reached"
                return page_num, None, "No state found"
                
            data = json.loads(match.group(1))
            
            for query in data.get('queries', []):
                if query.get('queryKey') and query['queryKey'][0] == 'finished-games':
                    games_data = query['state']['data']['games']
                    return page_num, games_data, "Success"
                    
            return page_num, None, "Games data not in queries"
            
        except Exception as e:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] Warning: Error fetching page {page_num} (Attempt {attempt+1}/{retries}): {e}")
            time.sleep(2) 
            
    return page_num, None, "Failed after max retries"

def get_known_match_ids(match_ids):
    """Check which of the given match IDs already exist in the database."""
    if not match_ids:
        return set()
    
    placeholders = ','.join(['?'] * len(match_ids))
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(f"SELECT match_id FROM matches WHERE match_id IN ({placeholders})", match_ids)
        return {row[0] for row in cursor.fetchall()}

def check_internet():
    """Test standard internet connectivity before proceeding."""
    try:
        requests.get("https://1.1.1.1", timeout=5)
        return True
    except (requests.ConnectionError, requests.Timeout):
        return False

def probe_true_limit():
    """Find out how many pages we can actually fetch before the backend cuts us off."""
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Checking internet connection...")
    if not check_internet():
        print(f"[{datetime.now().strftime('%H:%M:%S')}] 🚨 Offline! Internet disconnected.")
        raise Exception("Internet offline")

    print(f"[{datetime.now().strftime('%H:%M:%S')}] Probing true pagination limit...")
    
    # Binary search like approach or step approach to find the limit
    # We know it's around 24-25, let's step by 10
    step = 10
    current_page = 10
    max_page = 1
    
    while current_page <= 500: # sanity bound
        print(f"[{datetime.now().strftime('%H:%M:%S')}] Probing boundary at page {current_page}...")
        _, data, status = fetch_page_data(current_page)
        if data:
            max_page = current_page
            current_page += step
        else:
            # We found the drop-off block between max_page and current_page
            print(f"[{datetime.now().strftime('%H:%M:%S')}] Drop-off detected between {max_page} and {current_page}. Binary searching exact limit...")
            left = max_page
            right = current_page
            while left <= right:
                mid = (left + right) // 2
                print(f"[{datetime.now().strftime('%H:%M:%S')}] Testing exact boundary at page {mid}...")
                _, d, _ = fetch_page_data(mid)
                if d:
                    max_page = mid
                    left = mid + 1
                else:
                    right = mid - 1
            break
            
    print(f"[{datetime.now().strftime('%H:%M:%S')}] True page limit discovered: {max_page} pages")
    
    # Usually ~20-21 games per page
    # Approximate physical limit:
    estimated_games = max_page * 20
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Estimated exposed games window: ~{estimated_games}")
    
    return max_page, estimated_games

def main():
    print("--- 🕷️ 24/7 DYNAMIC AUTO-HARVESTER (STEP 1) ---")
    init_db()
    
    last_probe_time = 0
    true_page_limit = 24
    estimated_games_limit = 500
    
    # State for smoothed velocity calculation
    smoothed_velocity = 0.5  # default slow start
    last_cycle_start = time.time()
    
    while True:
        try:
            current_time = time.time()
            # Probe limits every hour (3600 seconds)
            if current_time - last_probe_time > 3600:
                true_page_limit, estimated_games_limit = probe_true_limit()
                last_probe_time = current_time
                
            print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Starting new harvest cycle...")
            
            page = 1
            new_games_found = 0
            stop_early = False
            consecutive_fully_known_pages = 0
            
            # Scrape pages chronologically until we hit already saved games
            cycle_start = time.time()
            while page <= true_page_limit and not stop_early:
                _, games_list, status = fetch_page_data(page)
                
                if not games_list:
                    print(f"[{datetime.now().strftime('%H:%M:%S')}] Page {page} returned no data. Stopping.")
                    break
                    
                # Extract IDs to check against DB
                page_match_ids = [g.get('id') for g in games_list if g.get('id')]
                known_ids = set()
                
                # Check DB in batches if needed, but 20 is fine for one IN clause
                if page_match_ids:
                    known_ids = get_known_match_ids(page_match_ids)
                
                # Filter out known games
                fresh_games = [g for g in games_list if g.get('id') not in known_ids]
                
                if fresh_games:
                    saved = save_matches_to_db_bulk(fresh_games)
                    new_games_found += saved
                    print(f"[{datetime.now().strftime('%H:%M:%S')}] Page {page}: Saved {saved} new matches.")
                
                # Stop condition: 2 consecutive pages where ALL matches are already known
                if page_match_ids and len(known_ids) >= len(page_match_ids):
                    consecutive_fully_known_pages += 1
                    print(f"[{datetime.now().strftime('%H:%M:%S')}] Page {page}: All {len(known_ids)} matches already known. (Consecutive: {consecutive_fully_known_pages}/2)")
                    if consecutive_fully_known_pages >= 2:
                        print(f"[{datetime.now().strftime('%H:%M:%S')}] Hit 2 consecutive fully known pages. Stopping pagination.")
                        stop_early = True
                else:
                    if len(known_ids) > 0:
                        print(f"[{datetime.now().strftime('%H:%M:%S')}] Page {page}: {len(known_ids)} known, {len(page_match_ids) - len(known_ids)} new.")
                    consecutive_fully_known_pages = 0
                
                page += 1
                
                if not stop_early:
                    time.sleep(0.5) # slightly polite delay between pages
            
            cycle_end = time.time()
            cycle_duration = cycle_end - cycle_start
            
            # Use total time elapsed since LAST cycle started to calculate true velocity
            total_elapsed_since_last = cycle_end - last_cycle_start
            
            # To avoid insane spikes if the loop was very fast/restarted immediately, assume minimum 1 minute window
            elapsed_minutes = max(total_elapsed_since_last / 60.0, 1.0)
            
            if new_games_found == 0:
                raw_games_per_minute = 0.0
            else:
                raw_games_per_minute = new_games_found / elapsed_minutes
                
            # Update the last cycle start to right now (before we sleep)
            last_cycle_start = time.time()
                
            # Exponential Moving Average (EMA) to smooth out velocity spikes
            # e.g., 70% weight to old velocity, 30% to the latest observation
            # But if the current burst is vastly higher than history, react faster (e.g. 50/50)
            alpha = 0.3
            if raw_games_per_minute > smoothed_velocity * 2:
                alpha = 0.5 
            
            smoothed_velocity = (smoothed_velocity * (1.0 - alpha)) + (raw_games_per_minute * alpha)
            
            # Ensure smoothed velocity never completely zeroes out so we don't sleep infinitely
            smoothed_velocity = max(0.1, smoothed_velocity)

            # Adaptive Sleep Calculation
            # We want to sleep such that we wake up when roughly ~50 games have occurred
            # If standard limit is 500, waiting for 50 limits our risk.
            safe_target_games = max(20, int(estimated_games_limit * 0.15)) 
            
            print(f"[{datetime.now().strftime('%H:%M:%S')}] Cycle summary: {new_games_found} new games.")
            
            sleep_mins = safe_target_games / smoothed_velocity
                
            # Clamp sleep times between 30 seconds and 15 minutes maximum
            sleep_mins = max(0.5, min(sleep_mins, 15.0))
            
            sleep_seconds = int(sleep_mins * 60)
            print(f"[{datetime.now().strftime('%H:%M:%S')}] Raw Velocity: {raw_games_per_minute:.1f}/min | Smoothed: ~{smoothed_velocity:.1f} games/min. Target safety: {safe_target_games} games.")
            print(f"[{datetime.now().strftime('%H:%M:%S')}] Sleeping for {sleep_seconds} seconds ({sleep_mins:.1f} mins).")
            
            # Overwrite last cycle start again just to include the sleep length perfectly for the next loop
            time.sleep(sleep_seconds)
            last_cycle_start = time.time() - sleep_seconds # Treat the start of the next cycle as happening BEFORE the sleep effectively, wait, no.
            # Correction: We want to measure the time from *now* (before sleep) until the END of the NEXT cycle. 
            # So setting last_cycle_start = time.time() right here is correct.
            last_cycle_start = time.time() - sleep_seconds
            
        except Exception as e:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] 🚨 ERROR in main loop: {e}")
            print(f"[{datetime.now().strftime('%H:%M:%S')}] Retrying in 60 seconds...")
            time.sleep(60)

if __name__ == "__main__":
    main()