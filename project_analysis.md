# HexTacToe AlphaZero Implementation Breakdown

## 1. Initial Training Methodology (Supervised Learning)
File: `engine/train_lean_plus.py`

Before starting reinforcement learning, the model is "bootstrapped" with professional/human knowledge to give it intuition.
- **Dataset**: `pro_moves_dataset.npz` containing over 2 million positions.
- **Hardware Optimization**: Implements an automatic VRAM tuner (`find_max_batch_size()`) that dynamically tests and finds the maximum safe batch size for the specific GPU before training.
- **Training Strategy**: Uses an 85/15 train-validation split, scaling the Learning Rate automatically based on the detected batch size. Uses standard Cross-Entropy Loss to teach the policy network to predict the exact move the human made.
- **Output**: Generates `gen_0.pth` (The starting "Champion" model) which is a functional intuition network ready for self-play.

## 2. "Lean Plus" Architecture Details
File: `engine/train_lean_plus.py`

A dual-headed PyTorch Residual Neural Network optimized for single-GPU environments.
- **Input Stem**: Takes a 2-channel 35x35 board representation, passing into 64 filters via a 3x3 Convolution, BatchNorm, and ReLU.
- **Residual Tower**: Contains **6 Residual Blocks**, each with 64 filters.
- **Policy Head**: 1x1 Convolution (2 filters) -> Flatten -> Fully Connected Layer outputting exactly 1,225 neurons (probabilities across the 35x35 board).
- **Value Head**: 1x1 Convolution (1 filter) -> Flatten -> Fully Connected Layer (256 neurons) -> Tanh output node forecasting Win (+1.0) or Loss (-1.0).

## 3. The Curriculum Overnight Script & RL Pipeline
Files: `engine/train_loop_curriculum.py`, `engine/run_self_play_curriculum.py`, `engine/train_rl.py`, `engine/arena.py`

The core automated reinforcement learning loop continuously runs three main steps in a persistent generation loop. It tracks the generation number to manage "Curriculum" updates.

### Step A: Self-Play (Data Generation)
- **Generates exactly 100 games** per iteration using `ProcessPoolExecutor` across available CPU cores.
- **Curriculum Mechanics:**
  - *MCTS Depth*: Starts very fast (`100 + generation * 15` simulations) and caps at 1,000 simulations.
  - *Exploration*: The number of early-game exploratory moves decreases as the AI gets smarter (`30 - generation // 2` moves, with a minimum of 10).
- **Blunder Detection/Punishment System**: A unique addition to the environment logic where if the AI has a known winning threat and doesn't take it, it is assigned a forced kill. Conversely, if it fails to block an opponent's clear win, the game instantly flags a loss ("Blunder Penalty") without further simulation computation.

### Step B: Candidate Training (train_rl.py)
- **Data Pool**: Loads the most recent 10 batches of self-play `.npz` files.
- **Early Stopping**: Unlike AlphaZero which trains continuously, this pipeline trains up to 50 max epochs with a `Patience of 2`. It monitors Validation Loss on an 80/20 split and halts training the moment it detects overfitting, saving the best iteration as `hex_resnet_lean_plus_candidate.pth`.
- **Loss Function**: AlphaZero loss combining Mean Squared Error (for the Value head prediction accuracy) and Cross Entropy (for mimicking the MCTS target probabilities).

### Step C: Arena Evaluation (arena.py)
- **Gladiator Match**: Plays **40 games** between the Candidate and the Champion using 150 MCTS simulations and a strict temperature of 0.1 (playing optimally).
- **Gatekeeper Threshold**: The candidate must achieve a > 55% win rate. If successful, it overwrites the Champion, becomes `gen_X.pth`, and triggers an automatic secondary evaluation against an external benchmark bot (`random_bot`/`SealBot`).

## 4. Architectural Differences: Your Setup vs. Original AlphaZero Paper

1. **Pre-Training (Tabula Rasa)**: 
   - *Your Setup*: Bootstrapped on 2 million human positions.
   - *AlphaZero*: Started randomly initialized with zero human pre-knowledge.
2. **Curriculum Learning**:
   - *Your Setup*: Dynamically scales MCTS depth and exploration length based on the generation number.
   - *AlphaZero*: Kept parameters (simulations and temperature limits) constant across the entire training run, using fixed Dirichlet noise for exploration.
3. **Execution Pipeline**:
   - *Your Setup*: Strictly sequential loop (Self-Play -> Wait -> Train -> Wait -> Arena evaluates replacing champion).
   - *AlphaZero*: Entirely asynchronous. Thousands of workers generate games continuously while a cluster trains the weights simultaneously without pausing.
4. **Network Scale**:
   - *Your Setup*: 6 Residual Blocks with 64 Filters (Optimized "Lean" to fit hardware limits).
   - *AlphaZero*: massive layout using 19 or 39 Residual Blocks with 256 Filters. 
5. **Epoch/Training Strategy**:
   - *Your Setup*: Uses an Early Stopping trigger to prevent overfitting on the finite batches of offline data.
   - *AlphaZero*: A continuous gradient descent stream across a rotating window of the last 500,000 games.
6. **Blunder Auto-Detection System**:
   - *Your Setup*: Hardcoded environment checks to shortcut MCTS if a clear win or forced blunder is present.
   - *AlphaZero*: Relied purely on MCTS discovery without any hardcoded chess/go threat checks determining the outcome.