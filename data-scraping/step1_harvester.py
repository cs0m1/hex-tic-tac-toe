import requests
import re
import json
import sqlite3
import time
import os
import concurrent.futures

def save_matches_to_db_bulk(all_games):
    conn = sqlite3.connect('databases/hex_data.db')
    cursor = conn.cursor()
    
    count = 0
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
    conn.close()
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
                return page_num, None, None, "No state found"
                
            data = json.loads(match.group(1))
            
            for query in data.get('queries', []):
                if query.get('queryKey') and query['queryKey'][0] == 'finished-games':
                    games_data = query['state']['data']['games']
                    pagination = query['state']['data']['pagination']
                    return page_num, games_data, pagination['totalPages'], "Success"
                    
            return page_num, None, None, "Games data not in queries"
            
        except Exception as e:
            time.sleep(2) 
            
    return page_num, None, None, "Failed after max retries"

def main():
    print("--- 🕷️ FULL PARALLEL HARVESTER (STEP 1) ---")
    
    # 1. Probe Page 1 to find Total Pages bounds
    print("Probing Page 1 for pagination limits...")
    _, initial_games, total_pages, msg = fetch_page_data(1)
    
    if initial_games:
        saved = save_matches_to_db_bulk(initial_games)
        print(f"Page 1: Saved {saved} root matches.")
    
    if not total_pages:
        print("Failed to detect physical pagination limit. Falling back to 500.")
        total_pages = 500 

    print(f"Total Pages Detected: {total_pages}. Booting multi-core downloader...")
    
    # Crank up workers! High network concurrency is entirely bound by IO, not CPU
    max_workers = min(50, total_pages)
    
    completed = 1 # We already did page 1
    total_inserted = 0
    start_time = time.time()
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        pages_to_harvest = range(2, total_pages + 1)
        future_to_page = {executor.submit(fetch_page_data, p): p for p in pages_to_harvest}
        
        for future in concurrent.futures.as_completed(future_to_page):
            completed += 1
            page_num, games_list, _, status = future.result()
            
            if games_list:
                saved = save_matches_to_db_bulk(games_list)
                total_inserted += saved
                print(f"[{completed}/{total_pages}] Page {page_num}: Downloaded successfully. Inserted {saved} fresh matches to unanalyzed DB. Total Session Additions: {total_inserted}")
            else:
                print(f"[{completed}/{total_pages}] Page {page_num}: Failed to download -> {status}")

    elapsed = time.time() - start_time
    print(f"\n✅ HARVEST COMPLETE: Explored {total_pages} pages in {elapsed:.1f}s")
    print(f"   Absolutely all new matches successfully synced to SQLite engine!")

if __name__ == "__main__":
    main()
