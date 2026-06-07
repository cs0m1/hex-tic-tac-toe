import sys
import os
import torch
import numpy as np
import time

# Add the engine directory to the Python path so we can import our model
current_dir = os.path.dirname(os.path.abspath(__file__))
engine_dir = os.path.abspath(os.path.join(current_dir, "../../../engine"))
if engine_dir not in sys.path:
    sys.path.append(engine_dir)

from train_lean_plus import HexResNet
from mcts import MCTS
from hex_env import HexEnv

class HexZeroBot:
    def __init__(self, time_limit=0.05):
        self.time_limit = time_limit
        self.last_depth = 0
        self._nodes = 0
        self.version = "v2.4"
        
        # Load the Champion Model
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = HexResNet(num_filters=64, num_blocks=6)
        
        # Try to load the model. If running from the evaluator, the path is relative to HexTacToeBots
        model_path = os.path.abspath(os.path.join(current_dir, "../../../training_data/hex_resnet_lean_plus.pth"))
        if os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        else:
            print(f"HexZero Warning: Could not find model at {model_path}. Using untrained weights.")
            
        self.model.to(self.device)
        self.model.eval()
        
    def sync_env_state(self, game):
        """Translates the evaluation framework's game state into our HexEnv state"""
        env = HexEnv()
        
        if hasattr(game.current_player, 'value'):
            our_id = game.current_player.value
        else:
            our_id = game.current_player
            
        if our_id == 1:
            env.current_player = 1
        else:
            env.current_player = 2
            
        env.board = np.zeros((35, 35), dtype=int)
        
        offset_q, offset_r = 17, 17
        
        for (q, r), player_enum in game.board.items():
            mapped_q = q + offset_q
            mapped_r = r + offset_r
            
            if 0 <= mapped_q < 35 and 0 <= mapped_r < 35:
                p_val = player_enum.value if hasattr(player_enum, 'value') else player_enum
                env.board[mapped_q, mapped_r] = p_val
                
        env.pieces_placed_this_turn = 2 - game.moves_left_in_turn
        env.total_moves = len(game.board)
        
        return env

    def find_immediate_threats(self, env):
        """
        Scans all valid moves to see if placing a piece immediately triggers a win condition.
        Returns: (winning_move_for_us, blocking_move_against_them)
        """
        valid_moves = env.get_valid_moves()
        our_player = env.current_player
        their_player = 3 - our_player
        
        win_move = None
        block_move = None
        
        # We need to import the njit check function
        from hex_env import check_win_njit

        for move in valid_moves:
            # Check if this move wins for US
            env.board[move[0], move[1]] = our_player
            if check_win_njit(env.board, move[0], move[1], our_player):
                win_move = move
                env.board[move[0], move[1]] = 0
                return win_move, None # Instant win, don't even bother checking the rest
            env.board[move[0], move[1]] = 0
            
            # Check if this move wins for THEM (so we need to block it)
            if block_move is None:
                env.board[move[0], move[1]] = their_player
                if check_win_njit(env.board, move[0], move[1], their_player):
                    block_move = move
                env.board[move[0], move[1]] = 0
                
        return win_move, block_move

    def get_move(self, game):
        """
        Dynamically returns iterative deepening yields that scale up infinitely 
        until evaluate.py intercepts with its deadline timer.
        """
        simulations_per_batch = 15 # Chunk size
        total_simulations_run = 0
        
        moves_needed = game.moves_left_in_turn
        
        # Create a persistent MCTS tree so knowledge spans across time-extension leaps!
        mcts = MCTS(self.model, self.device, num_simulations=simulations_per_batch)
        
        while True:
            total_simulations_run += simulations_per_batch
            self.last_depth = total_simulations_run
            self._nodes = total_simulations_run
            
            moves = []
            
            for i in range(moves_needed):
                env = self.sync_env_state(game)
                
                # AUTO KILL / AUTO BLOCK OVERRIDE
                win_move, block_move = self.find_immediate_threats(env)
                
                if win_move or block_move:
                    best_coord = win_move if win_move else block_move
                    action = best_coord[0] * 35 + best_coord[1]
                else:
                    # Run normal MCTS if no immediate threats
                    root_node = mcts.run(env)
                    
                    action_probs = mcts.get_action_probabilities(root_node, temperature=0.0)
                    
                    valid_moves_in_mcts = env.get_valid_moves()
                    valid_flat_indices = [(m[0] * 35 + m[1]) for m in valid_moves_in_mcts]
                    
                    mask = np.zeros(1225)
                    mask[valid_flat_indices] = 1.0
                    action_probs *= mask
                    
                    if np.sum(action_probs) == 0:
                        if valid_flat_indices:
                            action = np.random.choice(valid_flat_indices) # Play dynamically randomly instead of pure first valid!
                        else:
                            action = 0
                    else:
                        action = np.argmax(action_probs)
                        
                row, col = action // 35, action % 35
                q = row - 17
                r = col - 17
                
                moves.append((q, r))
                
                if i < moves_needed - 1:
                    if hasattr(game, 'current_player'):
                        game.board[(q, r)] = game.current_player
                    else:
                        game.board[(q, r)] = 1

            for q, r in moves:
                if (q, r) in game.board:
                    del game.board[(q, r)]
                    
            yield moves

    def __str__(self):
        return f"HexZero {self.version}"

def create_bot(time_limit=0.05):
    return HexZeroBot(time_limit)