import sqlite3

def create_db():
    conn = sqlite3.connect('hex_data.db')
    cursor = conn.cursor()

    # Create matches table
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS matches (
        match_id TEXT PRIMARY KEY,
        started_at INTEGER,
        finished_at INTEGER,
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
        moves_scraped BOOLEAN DEFAULT 0
    )
    ''')

    # Create moves table
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS moves (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        match_id TEXT,
        move_number INTEGER,
        player_id TEXT,
        player_elo INTEGER,
        x INTEGER,
        y INTEGER,
        timestamp INTEGER,
        time_taken_ms INTEGER,
        FOREIGN KEY(match_id) REFERENCES matches(match_id)
    )
    ''')

    conn.commit()
    conn.close()
    print("Database and tables created successfully (hex_data.db).")

if __name__ == "__main__":
    create_db()