import os
import json
import sqlite3
from http.server import HTTPServer, BaseHTTPRequestHandler

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'databases', 'ai_self_play.db')

class HexRequestHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/':
            self.send_response(200)
            self.send_header('Content-type', 'text/html')
            self.end_headers()
            
            html_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'index.html')
            with open(html_path, 'rb') as f:
                self.wfile.write(f.read())
                
        elif self.path == '/api/matches':
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            
            try:
                conn = sqlite3.connect(DB_PATH)
                c = conn.cursor()
                # Get the latest 100 matches
                try:
                    c.execute("SELECT match_id, winner, end_reason, timestamp FROM matches ORDER BY rowid DESC LIMIT 100")
                    matches = [{'match_id': row[0], 'winner': row[1], 'end_reason': row[2], 'timestamp': row[3]} for row in c.fetchall()]
                except Exception:
                    # Fallback if timestamp column doesn't exist
                    c.execute("SELECT match_id, winner, end_reason FROM matches ORDER BY rowid DESC LIMIT 100")
                    matches = [{'match_id': row[0], 'winner': row[1], 'end_reason': row[2], 'timestamp': 'N/A'} for row in c.fetchall()]
                
                # Fetch total moves for each match
                for match in matches:
                    c.execute("SELECT COUNT(*) FROM moves WHERE match_id = ?", (match['match_id'],))
                    match['total_moves'] = c.fetchone()[0]
                conn.close()
                self.wfile.write(json.dumps(matches).encode())
            except Exception as e:
                self.wfile.write(json.dumps({'error': str(e)}).encode())
                
        elif self.path.startswith('/api/match/'):
            match_id = self.path.split('/')[-1]
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            
            try:
                conn = sqlite3.connect(DB_PATH)
                c = conn.cursor()
                try:
                    c.execute("SELECT move_number, player, x, y, is_forced FROM moves WHERE match_id = ? ORDER BY move_number ASC", (match_id,))
                    moves = [{'move_number': row[0], 'player': row[1], 'x': row[2], 'y': row[3], 'is_forced': row[4] if len(row)>4 else 0} for row in c.fetchall()]
                except Exception as e:
                    # Fallback for old databases without is_forced
                    c.execute("SELECT move_number, player, x, y FROM moves WHERE match_id = ? ORDER BY move_number ASC", (match_id,))
                    moves = [{'move_number': row[0], 'player': row[1], 'x': row[2], 'y': row[3], 'is_forced': 0} for row in c.fetchall()]
                conn.close()
                self.wfile.write(json.dumps(moves).encode())
            except Exception as e:
                self.wfile.write(json.dumps({'error': str(e)}).encode())
                
        else:
            self.send_error(404)

def run():
    port = 8080
    server_address = ('', port)
    httpd = HTTPServer(server_address, HexRequestHandler)
    print(f'Starting web server on http://localhost:{port} ...')
    httpd.serve_forever()

if __name__ == '__main__':
    run()