import requests
import re
import json
import sqlite3
import time
import os
import concurrent.futures
import queue
import threading
from datetime import datetime

# ==========================================
# CONFIGURATION
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_DIR = os.path.join(BASE_DIR, 'databases')
os.makedirs(DB_DIR, exist_ok=True)

DB_PATH = os.path.join(DB_DIR, 'hex_data_v5.db')
WORKERS = 100  # SPEED DEMON MODE
BATCH_SIZE = 1000 

db_queue = queue.Queue()

# ==========================================
# DATABASE INITIALIZATION
# ==========================================
def setup_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute('PRAGMA journal_mode=WAL;')
    conn.execute('PRAGMA synchronous=NORMAL;')
    cursor = conn.cursor()
    
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS matches (
        match_id TEXT PRIMARY KEY,
        started_at INTEGER, finished_at INTEGER,
        player1_id TEXT, player1_displayName TEXT, player1_profileId TEXT, player1_elo INTEGER, player1_elo_change INTEGER,
        player2_id TEXT, player2_displayName TEXT, player2_profileId TEXT, player2_elo INTEGER, player2_elo_change INTEGER,
        is_rated INTEGER, visibility TEXT, 
        time_mode TEXT, time_turn_ms INTEGER, time_main_ms INTEGER, time_increment_ms INTEGER,
        move_count INTEGER, winning_player_id TEXT, 
        duration_ms INTEGER, win_reason TEXT, moves_scraped INTEGER DEFAULT 0
    )''')
    
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS moves (
        match_id TEXT, move_number INTEGER, player_id TEXT, player_elo INTEGER, 
        x INTEGER, y INTEGER, timestamp INTEGER, time_taken_ms INTEGER,
        PRIMARY KEY (match_id, move_number)
    )''')
    conn.commit()
    conn.close()

# ==========================================
# BACKGROUND DB WRITER THREAD
# ==========================================
def db_writer_worker():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    cursor = conn.cursor()
    moves_buffer, match_updates = [],[]
    
    while True:
        try:
            item = db_queue.get(timeout=3) 
            if item == "STOP": break
                
            match_id, moves, status = item
            if status == "SUCCESS" and moves:
                moves_buffer.extend(moves)
                match_updates.append((1, match_id))
            else:
                match_updates.append((-1, match_id)) 
                
            if len(moves_buffer) >= BATCH_SIZE:
                cursor.executemany('''
                    INSERT OR IGNORE INTO moves 
                    (match_id, move_number, player_id, player_elo, x, y, timestamp, time_taken_ms) 
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ''', moves_buffer)
                cursor.executemany('UPDATE matches SET moves_scraped = ? WHERE match_id = ?', match_updates)
                conn.commit()
                moves_buffer.clear()
                match_updates.clear()
                
            db_queue.task_done()
        except queue.Empty: continue
            
    if moves_buffer:
        cursor.executemany('INSERT OR IGNORE INTO moves VALUES (?, ?, ?, ?, ?, ?, ?, ?)', moves_buffer)
    if match_updates:
        cursor.executemany('UPDATE matches SET moves_scraped = ? WHERE match_id = ?', match_updates)
        
    conn.commit()
    conn.close()

# ==========================================
# PHASE 1: GET ALL MATCH IDs (RESUME & RETRY ENABLED)
# ==========================================
def fetch_all_matches():
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] 🕷️ PHASE 1: Time-Traveling through API...")
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # 🌟 NEW: Find the oldest match we already downloaded and resume from there!
    cursor.execute('SELECT MIN(finished_at) FROM matches WHERE finished_at IS NOT NULL')
    oldest_db_time = cursor.fetchone()[0]
    
    if oldest_db_time:
        current_timestamp = oldest_db_time - 1
        print(f"   -> Resuming time-travel from previous session...")
    else:
        current_timestamp = int(time.time() * 1000)
    
    session = requests.Session()
    total_matches_found = 0
    
    while True:
        url = f"https://hexo.did.science/api/finished-games?page=1&pageSize=50&baseTimestamp={current_timestamp}"
        
        success = False
        # 🌟 NEW: Retry loop! If the server lags, try again up to 5 times.
        for attempt in range(5):
            try:
                # Increased timeout to 15 seconds
                response = session.get(url, timeout=15)
                
                if response.status_code != 200:
                    print(f"\nServer threw a status {response.status_code}. Stopping Phase 1.")
                    break
                
                success = True
                break # Break out of the retry loop, we got the data!
                
            except requests.exceptions.Timeout:
                print(f"   -> Server lagging (Attempt {attempt+1}/5). Waiting 3 seconds...", end="\r")
                time.sleep(3)
            except Exception as e:
                print(f"\nUnexpected error: {e}")
                break
                
        if not success:
            print("\nServer failed to respond after 5 retries. Moving to Phase 2.")
            break
            
        data = response.json()
        games = data.get('games',[])
        if not games: 
            print("\nReached the literal dawn of time! No older games exist.")
            break
        
        inserts = []
        for g in games:
            p = g.get('players', [{}, {}])
            p1, p2 = p[0] if len(p) > 0 else {}, p[1] if len(p) > 1 else {}
            res = g.get('gameResult', {})
            opts = g.get('gameOptions', {})
            tc = opts.get('timeControl', {})
            
            inserts.append((
                g.get('id'), g.get('startedAt'), g.get('finishedAt'),
                p1.get('playerId'), p1.get('displayName'), p1.get('profileId'), p1.get('elo'), p1.get('eloChange'),
                p2.get('playerId'), p2.get('displayName'), p2.get('profileId'), p2.get('elo'), p2.get('eloChange'),
                1 if opts.get('rated') else 0, opts.get('visibility'),
                tc.get('mode'), tc.get('turnTimeMs'), tc.get('mainTimeMs'), tc.get('incrementMs'),
                g.get('moveCount'), res.get('winningPlayerId'), res.get('durationMs'), res.get('reason'), 0
            ))
            
        cursor.executemany('''
            INSERT OR IGNORE INTO matches 
            (match_id, started_at, finished_at, 
            player1_id, player1_displayName, player1_profileId, player1_elo, player1_elo_change,
            player2_id, player2_displayName, player2_profileId, player2_elo, player2_elo_change,
            is_rated, visibility, time_mode, time_turn_ms, time_main_ms, time_increment_ms,
            move_count, winning_player_id, duration_ms, win_reason, moves_scraped)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', inserts)
        conn.commit()
        
        total_matches_found += len(games)
        print(f"   -> Extracted {total_matches_found} new matches...", end="\r")
        
        oldest_game_in_batch = games[-1]
        current_timestamp = oldest_game_in_batch.get('finishedAt', current_timestamp) - 1
            
    conn.close()
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] ✅ Phase 1 Complete! {total_matches_found} new matches secured.")

# ==========================================
# PHASE 2: DOWNLOAD ALL MOVES
# ==========================================
def fetch_moves(match_id, session):
    url = f"https://hexo.did.science/games/{match_id}"
    try:
        response = session.get(url, timeout=10)
        if response.status_code != 200: return match_id, None, "FAILED"
            
        match = re.search(r'window\.__IH3T_DEHYDRATED_STATE__\s*=\s*({.*?});', response.text)
        if not match: return match_id, None, "FAILED"
            
        data = json.loads(match.group(1))
        
        for query in data.get('queries',[]):
            if query.get('queryKey') and query['queryKey'][0] == 'finished-games':
                game_data = query['state']['data']
                raw_moves = game_data.get('moves',[])
                players = {p['playerId']: p.get('elo', 0) for p in game_data.get('players',[])}
                
                moves_out =[]
                prev_time = game_data.get('startedAt', 0)
                
                for move in raw_moves:
                    t = move.get('timestamp', 0)
                    pid = move.get('playerId')
                    moves_out.append((
                        match_id, move.get('moveNumber'), pid, players.get(pid, 0),
                        move.get('x'), move.get('y'), t, max(0, t - prev_time) if prev_time else 0
                    ))
                    prev_time = t
                return match_id, moves_out, "SUCCESS"
        return match_id, None, "FAILED"
    except Exception:
        return match_id, None, "FAILED"

def main():
    print("======================================================")
    print(" 🏎️ INFINITY HEX: SPEED DEMON DOWNLOADER V3")
    print("======================================================")
    setup_db()
    
    # 1. Grab ALL matches using the Time Travel Exploit
    fetch_all_matches()
    
    # 2. Get unscraped matches from the DB
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('SELECT match_id FROM matches WHERE moves_scraped = 0')
    unscraped = [row[0] for row in cursor.fetchall()]
    conn.close()
    
    total = len(unscraped)
    if total == 0:
        print("\n🎉 Database is 100% up to date!")
        return
        
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] 🚀 PHASE 2: Downloading Moves for {total} matches...")
    
    db_thread = threading.Thread(target=db_writer_worker)
    db_thread.start()
    
    thread_local = threading.local()
    def get_session():
        if not hasattr(thread_local, "session"):
            thread_local.session = requests.Session()
        return thread_local.session
        
    def worker_task(match_id):
        session = get_session()
        m_id, moves, status = fetch_moves(match_id, session)
        db_queue.put((m_id, moves, status))

    start_time = time.time()
    completed = 0
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as executor:
        future_to_match = {executor.submit(worker_task, m): m for m in unscraped}
        for future in concurrent.futures.as_completed(future_to_match):
            completed += 1
            if completed % 100 == 0 or completed == total:
                elapsed = time.time() - start_time
                rate = completed / elapsed
                print(f"   -> Downloaded moves: {completed}/{total} matches... ({rate:.1f} matches/sec)", end="\r")
                
    print(f"\n\n[{datetime.now().strftime('%H:%M:%S')}] 💾 Network tasks finished. Writing to disk...")
    db_queue.put("STOP")
    db_thread.join()
    
    print(f"\n🏁 ALL DONE! The 44,000 game database is securely on your hard drive.")

if __name__ == "__main__":
    main()