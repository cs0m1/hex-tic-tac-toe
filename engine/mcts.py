import math
import numpy as np
import torch

class Node:
    __slots__ = ['parent', 'action', 'children', 'visit_count', 'value_sum', 'prior_prob', 'player']
    
    def __init__(self, parent=None, action=None, prior_prob=1.0, player=1):
        self.parent = parent
        self.action = action  # The move (0-1224) that created this node
        self.children = {}
        self.visit_count = 0
        self.value_sum = 0.0
        self.prior_prob = prior_prob
        self.player = player # Player who is about to make a move FROM this node
        
    def value(self):
        if self.visit_count == 0:
            return 0
        return self.value_sum / self.visit_count
        
    def expand(self, action_probs, next_player):
        """action_probs is a strictly masked probability array of valid moves"""
        for action, prob in action_probs.items():
            if action not in self.children:
                self.children[action] = Node(parent=self, action=action, prior_prob=prob, player=next_player)
                
    def expand_root(self, action_probs, root_player, dirichlet_alpha=0.3, dirichlet_eps=0.25):
        """Add Dirichlet noise to the root node to encourage exploration"""
        actions = list(action_probs.keys())
        noise = np.random.dirichlet([dirichlet_alpha] * len(actions))
        
        for i, action in enumerate(actions):
            prob = action_probs[action]
            # Mix the prior from the Neural Network with random noise
            mixed_prob = (1 - dirichlet_eps) * prob + dirichlet_eps * noise[i]
            if action not in self.children:
                self.children[action] = Node(parent=self, action=action, prior_prob=mixed_prob, player=root_player)

    def is_expanded(self):
        return len(self.children) > 0

class MCTS:
    def __init__(self, model, device, c_puct=1.5, num_simulations=400):
        self.model = model
        self.device = device
        self.c_puct = c_puct
        self.num_simulations = num_simulations
        
    def get_valid_moves(self, env):
        # Fetch proper legal tuples governed by HexEnv rules (like 8-hex radius)
        valid_tuples = env.get_valid_moves()
        # Convert tuples (q,r) back into the 1D neural network index (0-1224)
        valid_indices = [q * 35 + r for (q, r) in valid_tuples]
        return valid_indices
        
    def to_tensor(self, env):
        current_player = env.current_player
        opponent = 3 - current_player
        my_pieces = (env.board == current_player).astype(np.float32)
        op_pieces = (env.board == opponent).astype(np.float32)
        X = np.stack([my_pieces, op_pieces], axis=0) # [2, 35, 35]
        # PyTorch expects shape [Batch, Channels, H, W]
        return torch.tensor(X).unsqueeze(0).to(self.device)

    def select_child(self, node):
        best_score = -float('inf')
        best_child = None
        
        for child in node.children.values():
            q_val = child.value()
            # PUCT formula: U(s, a) = c_puct * P(s, a) * sqrt(N(s)) / (1 + N(s, a))
            u_val = self.c_puct * child.prior_prob * math.sqrt(node.visit_count) / (1 + child.visit_count)
            
            # The q_val is from the child's perspective (eval of the state after move).
            perspective_q_val = q_val if child.player == node.player else -q_val
            
            score = perspective_q_val + u_val
            if score > best_score:
                best_score = score
                best_child = child
                
        return best_child
        
    def backpropagate(self, node, value, leaf_player):
        while node is not None:
            node.visit_count += 1
            # Add value from this node's player's perspective
            perspective_value = value if node.player == leaf_player else -value
            node.value_sum += perspective_value
            node = node.parent

    # --- BATCHED MCTS API ---

    def select_leaf(self, root, root_env):
        """Traverse tree down to a leaf node. Returns state needed for batch eval."""
        node = root
        env = root_env.clone()
        search_path = [node]
        done = env.done
        reward = 0.0
        
        while node.is_expanded() and not done:
            node = self.select_child(node)
            action = node.action
            row, col = action // 35, action % 35
            board, reward, done, _ = env.step((row, col))
            search_path.append(node)
            
        return env, search_path, done, reward

    def process_eval(self, env, search_path, done, reward, policy=None, val=None):
        """Process NN output or terminal state and backpropagate."""
        node = search_path[-1]
        
        if not done:
            # Mask valid moves
            valid_moves = self.get_valid_moves(env)
            action_probs = {}
            prob_sum = 0.0
            
            if policy is not None:
                for move in valid_moves:
                    action_probs[move] = policy[move]
                    prob_sum += policy[move]
                    
            if prob_sum > 0:
                for move in action_probs:
                    action_probs[move] /= prob_sum
            else:
                for move in valid_moves:
                    action_probs[move] = 1.0 / len(valid_moves)
                    
            node.expand(action_probs, env.current_player)
            leaf_player = env.current_player
        else:
            if reward == 1:
                val = 1.0 
            elif reward == -1:
                val = -1.0
            else:
                val = 0.0
            leaf_player = env.current_player
                
        self.backpropagate(node, val, leaf_player)

    # --- SYNCHRONOUS SINGLE GAME MCTS (For compatibility) ---
    
    @torch.no_grad()
    def evaluate_leaf(self, env):
        tensor = self.to_tensor(env)
        policy_logits, value_eval = self.model(tensor)
        policy = torch.softmax(policy_logits.squeeze(0), dim=0).cpu().numpy()
        val = value_eval.item()
        
        valid_moves = self.get_valid_moves(env)
        
        # Mask out invalid moves
        action_probs = {}
        prob_sum = 0
        for move in valid_moves:
            action_probs[move] = policy[move]
            prob_sum += policy[move]
            
        # Re-normalize just the valid moves to sum to 1.0
        if prob_sum > 0:
            for move in action_probs:
                action_probs[move] /= prob_sum
        else:
            for move in valid_moves:
                action_probs[move] = 1.0 / len(valid_moves)
                
        return action_probs, val

    def run(self, root_env):
        root = Node(player=root_env.current_player)
        
        action_probs, val = self.evaluate_leaf(root_env)
        root.expand_root(action_probs, root_env.current_player)
        
        for _ in range(self.num_simulations):
            env, search_path, done, reward = self.select_leaf(root, root_env)
            
            policy, val = None, None
            if not done:
                tensor = self.to_tensor(env)
                with torch.inference_mode():
                    policy_logits, value_eval = self.model(tensor)
                    policy = torch.softmax(policy_logits.squeeze(0), dim=0).cpu().numpy()
                    val = value_eval.item()
                
            self.process_eval(env, search_path, done, reward, policy, val)
            
        return root

    def get_action_probabilities(self, root, temperature=1.0):
        action_visits = {action: child.visit_count for action, child in root.children.items()}
        actions = list(action_visits.keys())
        visits = np.array(list(action_visits.values()))
        
        if temperature == 0: # Competitive Play
            best_action = actions[np.argmax(visits)]
            probs = np.zeros(1225)
            probs[best_action] = 1.0
            return probs
            
        # Training / Exploration Play
        visits = visits ** (1.0 / temperature)
        probs = visits / np.sum(visits)
        
        full_probs = np.zeros(1225)
        for i, action in enumerate(actions):
            full_probs[action] = probs[i]
            
        return full_probs