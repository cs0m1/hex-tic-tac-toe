import time
import random
from hex_env import HexEnv

def run_benchmark(num_games=500):
    env = HexEnv()
    
    print("Warming up Numba JIT compiler (first run is always slow)...")
    env.reset()
    # Force compilation of all NJIT functions
    moves = env.get_valid_moves()
    # Play a few moves to ensure win checking compiles
    env.step(moves[0])
    for _ in range(12):
        moves = env.get_valid_moves()
        env.step(moves[0])
        
    print(f"✅ Warmup complete.\n")
    print(f"Starting raw engine speed test: Simulating {num_games} full random games...")
    start_time = time.time()
    
    total_moves = 0
    games_finished = 0
    
    for i in range(num_games):
        env.reset()
        move_counter = 0
        while not env.done:
            moves = env.get_valid_moves()
            if not moves:
                break
            
            # Pick a random valid move
            # Note: Python's random.choice is slightly slow, so actual C-level speed is even faster!
            move = random.choice(moves)
            env.step(move)
            
            total_moves += 1
            move_counter += 1
            
            # If the random game drags on forever inside the 35x35 box, tie it
            if move_counter > 500:
                break
                
        games_finished += 1

    end_time = time.time()
    elapsed = end_time - start_time
    moves_per_sec = total_moves / max(elapsed, 0.001)
    
    print("\n--- 🏎️ BENCHMARK RESULTS ---")
    print(f"Games Simulated: {games_finished}")
    print(f"Total Moves Executed: {total_moves}")
    print(f"Elapsed Time: {elapsed:.3f} seconds")
    print(f"🚀 ENGINE SPEED: {moves_per_sec:,.0f} moves / second")
    print("Note: The true engine limit is even higher (Python's exact 'random.choice' was the bottleneck here).")

if __name__ == '__main__':
    run_benchmark(1000)