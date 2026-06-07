import numpy as np
from numba import njit
from numba.typed import List

BOARD_SIZE = 35
CENTER = BOARD_SIZE // 2

@njit
def check_immediate_threat_njit(board, player):
    """
    Scans the entire board to determine if a player can win IN ONE TURN.
    Since a player places 2 pieces per turn, any 6-cell contiguous window 
    along any axis that contains at least 4 of their pieces and 0 opponent pieces 
    means they can fill the gaps and instantly win (e.g., 'X X . X X .' or 'X X X X . .').
    """
    # 3 Axes in Hex Coordinates
    directions = [(1, 0), (0, 1), (1, -1)]
    
    # We only need to start the 6-cell sliding window far enough from the edges 
    # to fit 6 cells
    for q in range(BOARD_SIZE):
        for r in range(BOARD_SIZE):
            for dq, dr in directions:
                end_q = q + dq * 5
                end_r = r + dr * 5
                
                # Ensure the 6-cell window fits on the board
                if 0 <= end_q < BOARD_SIZE and 0 <= end_r < BOARD_SIZE:
                    player_count = 0
                    empty_count = 0
                    
                    for step in range(6):
                        cell_q = q + dq * step
                        cell_r = r + dr * step
                        val = board[cell_q, cell_r]
                        if val == player:
                            player_count += 1
                        elif val == 0:
                            empty_count += 1
                        else:
                            break # Opponent piece blocks this entire window
                            
                    # If the window has exactly 6 cells of only player or empty space, 
                    # and the player already has 4+ pieces in it, it's an instant win.
                    if (player_count + empty_count) == 6 and player_count >= 4:
                        return True
                        
    return False

@njit
def check_win_njit(board, q, r, player):
    """
    Hyper-fast Numba compiled win checker.
    Evaluates the 3 hex axes centered only on the newly placed piece (q, r).
    """
    directions = [(1, 0), (0, 1), (1, -1)]
    
    for dq, dr in directions:
        count = 1
        
        # Check positive progression
        for step in range(1, 6):
            nq = q + dq * step
            nr = r + dr * step
            if 0 <= nq < BOARD_SIZE and 0 <= nr < BOARD_SIZE and board[nq, nr] == player:
                count += 1
                if count >= 6:
                    return True
            else:
                break
                
        # Check negative progression
        for step in range(1, 6):
            nq = q - dq * step
            nr = r - dr * step
            if 0 <= nq < BOARD_SIZE and 0 <= nr < BOARD_SIZE and board[nq, nr] == player:
                count += 1
                if count >= 6:
                    return True
            else:
                break
            
    return False

from numba import types

def generate_valid_moves(board, current_player, turn_number):
    """
    Scans the 35x35 matrix to find all legal coordinates using standard Python/NumPy logic.
    Strictly enforces the "within 8 hexes" rule without Numba compilation headaches.
    """
    # Core Game Rule: Player 1 places exactly at the center on Move 1
    if turn_number == 1:
        return [(CENTER, CENTER)]
        
    # Find active pieces to calculate distance from
    player_pieces = []
    for i in range(BOARD_SIZE):
        for j in range(BOARD_SIZE):
            if board[i, j] == current_player:
                player_pieces.append((i, j))
                
    # If the current player has no pieces (e.g. Player 2's very first turn)
    # The rule shifts to distance from ANY piece on the board
    if not player_pieces:
        for i in range(BOARD_SIZE):
            for j in range(BOARD_SIZE):
                if board[i, j] != 0:
                    player_pieces.append((i, j))

    valid_moves = []
    # Evaluate empty cells
    for q in range(BOARD_SIZE):
        for r in range(BOARD_SIZE):
            if board[q, r] == 0:
                min_dist = 999
                
                # Check axial distance to nearest valid piece
                for (pq, pr) in player_pieces:
                    # Axial Hexagonal distance formula
                    dist = (abs(q - pq) + abs(r - pr) + abs(q + r - (pq + pr))) // 2
                    if dist < min_dist:
                        min_dist = dist
                
                # Rule: At most 8 cells away
                if min_dist <= 8:
                    valid_moves.append((q, r))
                    
    return valid_moves

class HexEnv:
    """
    A fast Python Environment wrapper that interfaces with the Numba functions.
    Perfectly formatted for PyTorch CNN inputs or MCTS simulations.
    """
    def __init__(self):
        self.reset()
        
    def reset(self):
        self.board = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8)
        self.current_player = 1
        self.pieces_placed_this_turn = 0
        self.total_moves = 0
        self.done = False
        self.winner = 0
        return self.board
        
    def clone(self):
        new_env = HexEnv()
        new_env.board = np.copy(self.board)
        new_env.current_player = self.current_player
        new_env.pieces_placed_this_turn = self.pieces_placed_this_turn
        new_env.total_moves = self.total_moves
        new_env.done = self.done
        new_env.winner = self.winner
        return new_env

    def step(self, action):
        """
        Executes a move. 
        Action is a tuple: (q_index, r_index)
        """
        q, r = action
        
        if self.done:
            raise ValueError("Game is already finished.")
        if self.board[q, r] != 0:
            raise ValueError(f"Cell {q},{r} is already occupied.")
            
        # 1. Place Piece
        self.board[q, r] = self.current_player
        self.pieces_placed_this_turn += 1
        
        # 2. Check for Win Condition (6-in-a-row)
        if check_win_njit(self.board, q, r, self.current_player):
            self.done = True
            self.winner = self.current_player
            # Reward +1 for winning move
            return self.board.copy(), 1.0, True, {"msg": f"Player {self.current_player} won!"}
            
        # Increment global move counter
        self.total_moves += 1

        # 3. Handle Turn Transitions (1 piece Round 1, 2 pieces after)
        # Note: If self.total_moves == 1, this means they just placed the very first piece of the game.
        max_pieces = 1 if self.total_moves == 1 and self.pieces_placed_this_turn == 1 else 2
        
        if self.pieces_placed_this_turn >= max_pieces:
            # BLUNDER PENALTY CHECK
            # If the current player is ending their turn, check if they left an immediate threat
            # open for the opponent. If the opponent can win using the two pieces of their next turn
            # (e.g. they have 4 pieces and 2 empty spots), this player has blundered and instantly loses.
            opponent = 3 - self.current_player
            if self.has_winning_threat(opponent):
                self.done = True
                self.winner = opponent
                # Return reward as -1.0 because the current player blundered and LOST.
                return self.board.copy(), -1.0, True, {"msg": f"Player {self.current_player} blundered and Player {opponent} wins!"}
                
            self.current_player = opponent # Swap (1 -> 2 -> 1)
            self.pieces_placed_this_turn = 0
            
        return self.board.copy(), 0.0, False, {}
        
    def get_valid_moves(self):
        if self.done:
            return []
            
        turn_number = 1 if self.total_moves == 0 else 2
        return generate_valid_moves(self.board, self.current_player, turn_number)

    def has_winning_threat(self, player):
        """
        Returns True if the specified player can win on their very next turn 
        (i.e., they have a 4-piece chain with 2 open gaps they can fill).
        """
        return check_immediate_threat_njit(self.board, player)
