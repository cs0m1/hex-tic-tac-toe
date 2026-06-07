# KrakenBot Speed Improvements: A Guide for Optimizing Lean Plus

While KrakenBot currently has some issues with draw rates and rule interpretations, its **systems engineering and throughput architecture** are highly advanced. It generates self-play data orders of magnitude faster than a standard Python `ProcessPoolExecutor` implementation. 

If you want to dramatically increase the Self-Play speed of your "HexTacToe AlphaZero/Lean Plus" engine, here are the architectural upgrades you can extract from KrakenBot and implement in your own pipeline.

---

## 1. Cythonizing the Game Environment (The 100x CPU Speedup)

In standard Python environments, game engines use dictionaries, classes, and tuples to represent the board state. Every time MCTS does a rollout or traverses a tree, the CPU spends most of its time allocating memory for objects and doing dictionary lookups.

**How KrakenBot does it:**
KrakenBot rewrites the core game engine (`CyGameState`) and the MCTS traversal (`select_leaf`, `backprop`) in **Cython**, compiling them down to pure C. 

**How to implement this in your project:**
1. **Flatten the Board:** Stop using dictionaries (e.g., `{(x, y): player}`) to represent the 35x35 board during MCTS search. Instead, represent it as a flat 1-dimensional C-array of integers: `cdef int board[1225]`.
2. **C-Level Win Checking:** Write your horizontal, vertical, and diagonal win-checking loops (`_check_win_c`) entirely using `nogil` C loops. Array lookups (`board[q * 35 + r]`) in C are instantaneous compared to Python dictionary `.get()` methods.
3. **Cythonize the MCTS Path:** In your MCTS `select_leaf` function, you are likely keeping a Python `list` of the nodes visited to backpropagate later. KrakenBot uses pre-allocated C-arrays (e.g., `cdef int st_q[100]`) as a stack to track the path without allocating a single Python object during tree traversal.

---

## 2. Advanced Multi-Processing: The Async CPU-GPU Pipeline

Your current setup likely uses a standard `ProcessPoolExecutor` where 100 separate games run in parallel. If each game calls the Neural Network, the GPU either context switches heavily or the games stall waiting for a single batched inference server. 

**How KrakenBot does it:**
KrakenBot separates the **CPU tree traversal** from the **GPU Neural Network inference** and overlaps them using a double-buffered pipeline architecture.

**How to implement this in your project:**
1. **The Shared Memory Buffer:** Create static PyTorch tensors in shared memory (`torch.zeros(batch_size, 2, 35, 35).share_memory_()`). When a CPU worker reaches a leaf node that needs evaluation, it writes the 35x35 board state directly directly into this shared tensor buffer. 
2. **The Worker-Main Relationship:** 
   - You launch e.g. 8 CPU worker processes. They own the game states and the MCTS trees.
   - The Main Process strictly manages the GPU.
3. **The Interleaving Tick-Tock (Pipelining):**
   - **Simulation $K$:** CPU Workers traverse their trees until they hit leaf nodes. They write board states into *Shared Buffer A* and trigger a barrier.
   - **Simulation $K+1$:** CPU Workers begin walking down their trees for the *next* simulation (doing pure C-level math and checks).
   - **Simultaneously:** The Main Process takes *Shared Buffer A*, pushes all 256 games through the ResNet on the GPU in one massive batch, and writes the Value/Policy results into a *Shared Result Buffer*.
   - By the time the workers finish walking their tree for $K+1$, the GPU has finished the network forward pass for $K$. The workers apply the backpropagation for $K$ and immediately write the new leaf nodes for $K+1$ into *Shared Buffer B*.

This prevents the GPU from ever idling while waiting for the CPU, and prevents the CPU from idling while waiting for the GPU.

---

## 3. Batched Tree Evaluations

During your Curriculum setup, you might encounter situations where multiple games are at the root node and need their trees initialized.

**How KrakenBot does it:**
Rather than feeding one board at a time into the network to initialize MCTS roots, KrakenBot checks which worker slots need a new game, batches all of those starting boards together into a single PyTorch tensor, and fires one batched forward pass to get the prior probabilities for all new games simultaneously.

---

## 4. Vectorized Pre-computation for Targets

During training (`train_loop.py`), when you calculate targets or masks (like KrakenBot does for its auxiliary chain predictions), doing loops in Python is exceptionally slow.

**How KrakenBot does it:**
KrakenBot uses Numpy to precalculate every single winning-window index mask at the start of the script. When it needs to calculate loss masks for the game board, it uses advanced Numpy array indexing (`np.where`, axis sums, and boolean masking). 

**How to implement this in your project:**
Whenever you calculate your Custom Blunder logic, or any target mask for your loss functions, ensure you use vector masks instead of `for i in range(35): for j in range(35):`. Pre-define your Win-Condition coordinate arrays on script load, so that applying them to a batch of 256 games is a single matrix multiplication or boolean slice rather than millions of Python loop iterations.

---

## Summary of Action Checklist for Lean Plus
If you want to achieve KrakenBot's throughput speed without inheriting its ruleset or draw bugs:
1. **(Medium Effort)** Convert your $35 \times 35$ Environment class into a `.pyx` Cython extension, backed by a 1D C-array.
2. **(High Effort)** Refactor `run_self_play_curriculum.py`. Move away from `ProcessPoolExecutor`. Use `torch.multiprocessing`, designate the Main process as the sole GPU inferencer, and have workers write to `share_memory_()` PyTorch tensors.
3. **(Low Effort)** Ensure root MCTS nodes in self-play do batched network evaluations at the start of a turn, rather than one-by-one.