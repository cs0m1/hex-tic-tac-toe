import os
import torch
import numpy as np
import time
import argparse
import concurrent.futures
from rich._spinners import SPINNERS
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn, TimeRemainingColumn
from rich.live import Live
from rich.table import Table
from rich.panel import Panel
from rich.console import Group
from rich.layout import Layout
from hex_env import HexEnv
from train_lean_plus import HexResNet
from mcts import MCTS

# =========================================================
# ⚙️ DYNAMIC CURRICULUM HYPERPARAMETERS
# =========================================================
# Increased scaling to saturate GPU queues
NUM_GAMES = 200            

def get_dynamic_params(generation):
    """
    Scales complexity as the AI gets smarter over generations.
    """
    # Start with robust base 200 sim MCTS, pushing higher to stress CPU
    mcts_sims = min(200 + (generation * 20), 1000) 
    
    # 30 explores early to build diverse openings, tightens to 10 as it masters the game
    explore_moves = max(30 - (generation // 2), 10)
    
    return mcts_sims, explore_moves, 500 # max_moves stays safe at 500

def save_to_db(all_game_records, generation):
    import sqlite3
    import uuid
    os.makedirs('../databases', exist_ok=True)
    conn = sqlite3.connect('../databases/ai_self_play.db')
    cur = conn.cursor()
    
    # Ensure backward compatibility with newly added generation column
    cur.execute('''CREATE TABLE IF NOT EXISTS matches (match_id TEXT PRIMARY KEY, player1_elo INTEGER, player2_elo INTEGER, winner INTEGER, moves_scraped INTEGER DEFAULT 1)''')
    try:
        cur.execute("ALTER TABLE matches ADD COLUMN generation INTEGER DEFAULT 0")
    except sqlite3.OperationalError:
        pass # Column already exists
    try:
        cur.execute("ALTER TABLE matches ADD COLUMN end_reason TEXT")
    except sqlite3.OperationalError:
        pass
    try:
        cur.execute("ALTER TABLE matches ADD COLUMN timestamp TEXT")
    except sqlite3.OperationalError:
        pass
    cur.execute('''CREATE TABLE IF NOT EXISTS moves (match_id TEXT, move_number INTEGER, player INTEGER, x INTEGER, y INTEGER, FOREIGN KEY(match_id) REFERENCES matches(match_id))''')
    
    try:
        cur.execute("ALTER TABLE moves ADD COLUMN is_forced INTEGER DEFAULT 0")
    except sqlite3.OperationalError:
        pass # Column already exists
        
    from datetime import datetime
    for raw_moves, winner, end_reason in all_game_records:
        if not raw_moves: continue
        match_id = f"AI_CURR_G{generation}_{uuid.uuid4().hex[:8]}"
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cur.execute("INSERT INTO matches (match_id, player1_elo, player2_elo, winner, end_reason, timestamp, generation) VALUES (?, 1500, 1500, ?, ?, ?, ?)", (match_id, winner, end_reason, timestamp, generation))
        for move_num, (player, x, y, is_forced) in enumerate(raw_moves, 1):
            cur.execute("INSERT INTO moves (match_id, move_number, player, x, y, is_forced) VALUES (?, ?, ?, ?, ?, ?)", (match_id, move_num, player, x, y, is_forced))
    conn.commit()
    conn.close()

import multiprocessing as mp
from mcts import Node

def run_isolated_batched_worker(worker_id, games_per_worker, generation):
    """
    Isolated Worker Process. 
    It creates its own Local Model on the GPU (or CPU) and manages multiple games.
    It evaluates MCTS leaf nodes in localized mini-batches.
    Completely zero IPC during active gameplay. Massive throughput.
    """
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # CRITICAL: We enforce torch.inference_mode() / no_grad implicitly everywhere
    # during self play to prevent the GPU tracking huge backpropagation trees in RAM
    with torch.no_grad():
        model = HexResNet(num_filters=64, num_blocks=6)
        model.load_state_dict(torch.load('../training_data/checkpoints/gen_0.pth', map_location=device))
        model.to(device)
        model.eval()
        
        # JIT tracing / freezing can sometimes help models that just evaluate static shapes natively
        # we will just enforce strong eval state
        for param in model.parameters():
            param.requires_grad = False

    mcts_sims, explore_moves, max_moves = get_dynamic_params(generation)
    mcts_engine = MCTS(model, device)
    
    games = [HexEnv() for _ in range(games_per_worker)]
    roots = [Node(player=env.current_player) for env in games]
    
    # Init Roots Local Batch
    with torch.no_grad():
        batch_tensors = torch.stack([mcts_engine.to_tensor(env).squeeze(0) for env in games]).to(device)
        policy_logits, _ = model(batch_tensors)
        policies = torch.softmax(policy_logits, dim=1).cpu().numpy()
        
    for i, env in enumerate(games):
        probs = policies[i]
        valid_indices = mcts_engine.get_valid_moves(env)
        action_probs = {}
        prob_sum = 0.0
        for move in valid_indices:
            action_probs[move] = probs[move]
            prob_sum += probs[move]
        if prob_sum > 0:
            for move in action_probs: action_probs[move] /= prob_sum
        else:
            for move in valid_indices: action_probs[move] = 1.0 / len(valid_indices)
        roots[i].expand_root(action_probs, env.current_player)

    game_histories = [[] for _ in range(games_per_worker)]
    raw_moves_list = [[] for _ in range(games_per_worker)]
    end_reasons = ["Normal"] * games_per_worker
    finished_flags = [False] * games_per_worker
    
    turns_played = 0
    all_game_records = []
    all_X, all_y_pol, all_y_val = [], [], []

    while not all(finished_flags) and turns_played < max_moves:
        current_temp = 1.0 if turns_played < explore_moves else 0.0
        
        active_indices = [i for i, finished in enumerate(finished_flags) if not finished]
        
        # Blunder checks
        for i in active_indices:
            env = games[i]
            if turns_played > 10 and env.pieces_placed_this_turn == 0:
                if env.has_winning_threat(env.current_player):
                    valid_moves = env.get_valid_moves()
                    q, r = valid_moves[0]
                    action_probs = np.zeros(35*35, dtype=np.float32)
                    action_probs[q * 35 + r] = 1.0
                    state_tensor = mcts_engine.to_tensor(env).squeeze(0).cpu().numpy()
                    game_histories[i].append((state_tensor, action_probs, env.current_player))
                    raw_moves_list[i].append((env.current_player, q, r, 1))
                    env.winner = env.current_player
                    end_reasons[i] = "Auto-Kill"
                    finished_flags[i] = True
                    
        active_indices = [i for i, finished in enumerate(finished_flags) if not finished]
        if not active_indices: break

        # Local Batched MCTS
        for _ in range(mcts_sims):
            leaf_states = []
            batch_tensors = []
            batch_indices = []
            
            for list_idx, i in enumerate(active_indices):
                leaf_env, search_path, done, reward = mcts_engine.select_leaf(roots[i], games[i])
                leaf_states.append((leaf_env, search_path, done, reward))
                if not done:
                    batch_tensors.append(mcts_engine.to_tensor(leaf_env).squeeze(0))
                    batch_indices.append(list_idx)
            
            policies, values = None, None
            if batch_tensors:
                with torch.inference_mode(): # inference_mode is even faster than no_grad for Pure evaluation
                    b_stack = torch.stack(batch_tensors).to(device)
                    p_logits, v_evals = model(b_stack)
                    policies = torch.softmax(p_logits, dim=1).cpu().numpy()
                    values = v_evals.cpu().numpy()
            
            gpu_idx = 0
            for list_idx, (leaf_env, search_path, done, reward) in enumerate(leaf_states):
                policy, val = None, None
                if not done:
                    policy = policies[gpu_idx]
                    val = float(values[gpu_idx][0])
                    gpu_idx += 1
                mcts_engine.process_eval(leaf_env, search_path, done, reward, policy, val)

        # Move Selection & Root Re-Init
        init_tensors = []
        init_indices = []

        for list_idx, i in enumerate(active_indices):
            env = games[i]
            action_probs = mcts_engine.get_action_probabilities(roots[i], temperature=current_temp)
            state_tensor = mcts_engine.to_tensor(env).squeeze(0).cpu().numpy()
            game_histories[i].append((state_tensor, action_probs, env.current_player))
            
            action = np.random.choice(len(action_probs), p=action_probs)
            row, col = action // 35, action % 35
            
            board, reward, done, _ = env.step((row, col))
            raw_moves_list[i].append((env.current_player, row, col, 0))
            
            if done:
                finished_flags[i] = True
            else:
                if env.pieces_placed_this_turn == 0:
                    next_player = env.current_player
                    if env.has_winning_threat(next_player):
                        env.winner = next_player
                        env.done = True
                        end_reasons[i] = "Blunder Penalty"
                        finished_flags[i] = True
                        continue
                
                roots[i] = Node(player=env.current_player)
                init_tensors.append(mcts_engine.to_tensor(env).squeeze(0))
                init_indices.append(i)

        if init_tensors:
            with torch.inference_mode():
                b_stack = torch.stack(init_tensors).to(device)
                p_logits, _ = model(b_stack)
                init_policies = torch.softmax(p_logits, dim=1).cpu().numpy()
                
            for idx_in_batch, original_i in enumerate(init_indices):
                probs = init_policies[idx_in_batch]
                valid_indices = mcts_engine.get_valid_moves(games[original_i])
                action_probs = {}
                prob_sum = 0.0
                for move in valid_indices:
                    action_probs[move] = probs[move]
                    prob_sum += probs[move]
                if prob_sum > 0:
                    for move in action_probs: action_probs[move] /= prob_sum
                else:
                    for move in valid_indices: action_probs[move] = 1.0 / len(valid_indices)
                roots[original_i].expand_root(action_probs, games[original_i].current_player)

        turns_played += 1

    # Format Results
    for i in range(games_per_worker):
        env = games[i]
        winner = env.winner
        end_reason = end_reasons[i]
        raw_moves = raw_moves_list[i]
        
        rl_data_X_local, rl_data_y_pol_local, rl_data_y_val_local = [], [], []
        for state, pi, player_who_moved in game_histories[i]:
            rl_data_X_local.append(state)
            rl_data_y_pol_local.append(pi)
            if winner == 0: v = -1.0
            elif winner == player_who_moved: v = 1.0
            else: v = -1.0
            rl_data_y_val_local.append(v)
            
        all_X.extend(rl_data_X_local)
        all_y_pol.extend(rl_data_y_pol_local)
        all_y_val.extend(rl_data_y_val_local)
        all_game_records.append((raw_moves, winner, end_reason))

    return all_X, all_y_pol, all_y_val, all_game_records


def generate_self_play_data(generation):
    try: torch.multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError: pass
    
    start_time = time.time()
    num_cores = min(os.cpu_count() or 4, 32)
    games_per_worker = max(1, NUM_GAMES // num_cores)
    
    all_X, all_y_pol, all_y_val, all_game_records = [], [], [], []
    
    # Initialize Rich Layout
    overall_progress = Progress(
        SpinnerColumn("dots2", style="cyan"),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(bar_width=40, style="blue", complete_style="cyan"),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TextColumn("•"),
        TimeElapsedColumn(),
        TextColumn("• ETA:"),
        TimeRemainingColumn(),
    )
    
    task_id = overall_progress.add_task(f"Self-Play Generation {generation}", total=NUM_GAMES)
    
    layout = Layout()
    layout.split(
        Layout(name="header", size=3),
        Layout(overall_progress)
    )
    
    layout["header"].update(Panel(f"[bold cyan]⚔️ BATCHED ALPHAZERO EXECUTOR[/bold cyan] - Generation {generation}\n[dim]Worker Cores: {num_cores} | Games: {NUM_GAMES}[/dim]", border_style="cyan"))

    with Live(layout, refresh_per_second=4) as live:
        with concurrent.futures.ProcessPoolExecutor(max_workers=num_cores) as executor:
            futures = []
            games_assigned = 0
            for i in range(num_cores):
                chunk = games_per_worker
                if i == num_cores - 1:
                    chunk = NUM_GAMES - games_assigned
                futures.append(executor.submit(run_isolated_batched_worker, i, chunk, generation))
                games_assigned += chunk
                
            completed_games = 0
            for future in concurrent.futures.as_completed(futures):
                x, y_pol, y_val, game_records = future.result()
                all_X.extend(x)
                all_y_pol.extend(y_pol)
                all_y_val.extend(y_val)
                all_game_records.extend(game_records)
                completed_games += len(game_records)
                
                # Update progress bar
                overall_progress.update(task_id, advance=len(game_records))

    elapsed = time.time() - start_time
    print(f"\n[green]✅ GENERATION COMPLETE[/green] - Elapsed Time: [cyan]{elapsed:.1f}s[/cyan]")
    
    os.makedirs('../training_data/self_play', exist_ok=True)
    out_path = f'../training_data/self_play/batch_{int(time.time())}.npz'
    np.savez_compressed(out_path, X=np.array(all_X, dtype=np.float32), y_policy=np.array(all_y_pol, dtype=np.float32), y_value=np.array(all_y_val, dtype=np.float32))
    save_to_db(all_game_records, generation)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--gen', type=int, default=1, help="Current generation number for curriculum scaling")
    args = parser.parse_args()
    generate_self_play_data(args.gen)
