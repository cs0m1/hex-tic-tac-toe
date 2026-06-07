import sqlite3
import pandas as pd
import os
import time
from hex_env import HexEnv, BOARD_SIZE

def extract_winning_gaps(env, player, first_x, first_y):
    # Pure Python extractor to find exactly WHERE the missed mate was
    # and map it back to DB coordinates for the user.
    directions = [(1, 0), (0, 1), (1, -1)]
    board_size = BOARD_SIZE
    center = board_size // 2
    
    for q in range(board_size):
        for r in range(board_size):
            for dq, dr in directions:
                end_q = q + dq * 5
                end_r = r + dr * 5
                if 0 <= end_q < board_size and 0 <= end_r < board_size:
                    p_count = 0
                    e_count = 0
                    gaps = []
                    valid_window = True
                    for step in range(6):
                        cq = q + dq * step
                        cr = r + dr * step
                        val = env.board[cq, cr]
                        if val == player:
                            p_count += 1
                        elif val == 0:
                            e_count += 1
                            # Map normalized internal coord back to raw DB coord
                            db_x = cq - center + first_x
                            db_y = cr - center + first_y
                            gaps.append((db_x, db_y))
                        else:
                            valid_window = False
                            break
                    if valid_window and (p_count + e_count) == 6 and p_count >= 4:
                        return gaps
    return []

def run_threat_verification():
    print("--- ⚔️ WINNING THREAT VERIFICATION ---")
    
    db_path = os.path.join('..', 'databases', 'hex_data.db')
    conn = sqlite3.connect(db_path)
    
    # Query games that mathematically fit in our 35x35 tensor to ensure clean logic testing
    query = '''
    SELECT m.match_id
    FROM matches m
    JOIN moves v ON m.match_id = v.match_id
    WHERE m.win_reason = 'six-in-a-row' AND m.moves_scraped = 1
    GROUP BY m.match_id
    HAVING (MAX(v.x) - MIN(v.x)) <= 33 AND (MAX(v.y) - MIN(v.y)) <= 33
    LIMIT 10
    '''
    
    match_ids_df = pd.read_sql_query(query, conn)
    match_ids = match_ids_df['match_id'].tolist()
    
    print(f"Testing {len(match_ids)} eligible 'six-in-a-row' matches...")
    
    true_positives = 0
    false_negatives = 0
    human_missed_wins = 0
    total_moves_analyzed = 0
    
    start_time = time.time()
    
    for idx, match_id in enumerate(match_ids):
        moves_df = pd.read_sql_query(f'SELECT x, y, player_id FROM moves WHERE match_id = "{match_id}" ORDER BY move_number', conn)
        
        if len(moves_df) == 0:
            continue
            
        env = HexEnv()
        first_x = moves_df.iloc[0]['x']
        first_y = moves_df.iloc[0]['y']
        
        # We need to know who won
        winning_player_db = moves_df.iloc[-1]['player_id']
        
        # Track when a player started their turn
        turn_start_threat = False
        active_player = -1
        
        for i, row in moves_df.iterrows():
            total_moves_analyzed += 1
            norm_x = int((row['x'] - first_x) + (BOARD_SIZE // 2))
            norm_y = int((row['y'] - first_y) + (BOARD_SIZE // 2))
            
            if norm_x < 0 or norm_x >= BOARD_SIZE or norm_y < 0 or norm_y >= BOARD_SIZE:
                break  # Skip games that drifted off our relative 35x35 mapping

            # If this is the FIRST piece a player is placing this turn
            if env.pieces_placed_this_turn == 0:
                active_player = env.current_player
                # Does the engine think they can win RIGHT NOW?
                turn_start_threat = env.has_winning_threat(active_player)
                
            try:
                board, reward, done, info = env.step((norm_x, norm_y))
            except ValueError:
                break # Bad data
                
            # If the game is done, the person won!
            if done:
                if turn_start_threat:
                    # The engine predicted they would win on this turn, and they did!
                    true_positives += 1
                else:
                    # The player won, but our engine did NOT see a threat at the start of their turn!
                    false_negatives += 1
                    if false_negatives <= 2:
                        print(f"\n❌ False Negative on Match {match_id}: Engine missed a true win!")
                        print(f"DEBUG: Found missing threat at turn {i} for player {winning_player_db}. Placed move at {norm_x}, {norm_y}")
                        # Print relevant local board context (a 11x11 window around the placement)
                        min_x, max_x = max(0, norm_x - 5), min(35, norm_x + 6)
                        min_y, max_y = max(0, norm_y - 5), min(35, norm_y + 6)
                        print("Local Board State Before Placements:")
                        local_board = env.board[min_x:max_x, min_y:max_y]
                        for row in local_board:
                            print("".join(str(c) if c!=0 else "." for c in row))
                break
                
            # If they just finished their turn (pieces_placed_this_turn reset to 0),
            # but they DID NOT win, yet the engine said they HAD a threat at the start of the turn:
            if env.pieces_placed_this_turn == 0 and turn_start_threat:
                human_missed_wins += 1
                if human_missed_wins <= 5:
                    # Print exact details so the user can verify
                    winning_coords = extract_winning_gaps(env, active_player, first_x, first_y)
                    print(f"👀 BLUNDER in Match: {match_id}")
                    print(f"   => Player {active_player} missed a forced win on Move {i} (DB Index).")
                    print(f"   => Optimal placement to instantly win was: {winning_coords}\n")

    conn.close()
    elapsed = time.time() - start_time
    
    print("\n--- 🏎️ BENCHMARK & RESULTS ---")
    print(f"Total Matches Evaluated: {len(match_ids)}")
    print(f"Total Individual Placements Processed: {total_moves_analyzed:,}")
    print(f"Speed: {(total_moves_analyzed / elapsed):,.0f} moves analyzed per second\n")
    print(f"✅ True Positives (Engine predicted exact win): {true_positives}")
    print(f"❌ False Negatives (Engine was blind to a win): {false_negatives}")
    print(f"👀 Human Blunders (Engine saw win, human missed it): {human_missed_wins}")

if __name__ == "__main__":
    run_threat_verification()