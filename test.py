import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import random
from collections import defaultdict, deque
import matplotlib.pyplot as plt

class TicTacToeEnvironment:
    """
    Tic-tac-toe environment for reinforcement learning.
    State: 3x3 board represented as 1D array (0=empty, 1=player1, -1=player2)
    Actions: positions 0-8 corresponding to board positions
    """
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        """Reset the game to initial state"""
        self.board = np.zeros(9, dtype=int)
        self.current_player = 1
        self.done = False
        return self.board.copy()
    
    def get_valid_actions(self):
        """Get list of valid moves (empty positions)"""
        return [i for i in range(9) if self.board[i] == 0]
    
    def step(self, action):
        """
        Take an action and return (next_state, reward, done, info)
        """
        if self.done or action not in self.get_valid_actions():
            return self.board.copy(), -10, True, {"invalid_move": True}
        
        # Make the move
        self.board[action] = self.current_player
        
        # Check for win/draw
        reward = 0
        winner = self.check_winner()
        
        if winner == self.current_player:
            reward = 1  # Win
            self.done = True
        elif winner == -self.current_player:
            reward = -1  # Loss
            self.done = True
        elif len(self.get_valid_actions()) == 0:
            reward = 0  # Draw
            self.done = True
        
        # Switch players
        self.current_player *= -1
        
        return self.board.copy(), reward, self.done, {}
    
    def check_winner(self):
        """Check if there's a winner. Returns 1, -1, or 0"""
        # Reshape to 3x3 for easier checking
        board_2d = self.board.reshape(3, 3)
        
        # Check rows, columns, and diagonals
        for i in range(3):
            if abs(sum(board_2d[i, :])) == 3:  # Row
                return board_2d[i, 0]
            if abs(sum(board_2d[:, i])) == 3:  # Column
                return board_2d[0, i]
        
        # Diagonals
        if abs(board_2d[0,0] + board_2d[1,1] + board_2d[2,2]) == 3:
            return board_2d[1,1]
        if abs(board_2d[0,2] + board_2d[1,1] + board_2d[2,0]) == 3:
            return board_2d[1,1]
        
        return 0
    
    def render(self):
        """Print the current board state"""
        symbols = {0: ' ', 1: 'X', -1: 'O'}
        board_2d = self.board.reshape(3, 3)
        print("\n  0 | 1 | 2 ")
        print("  --|---|-- ")
        for i in range(3):
            row = f"{i} "
            for j in range(3):
                row += f"{symbols[board_2d[i,j]]} |"
            print(row[:-1])
            if i < 2:
                print("  --|---|-- ")


class QLearningAgent:
    """
    Classic Q-Learning agent using tabular method
    """
    
    def __init__(self, learning_rate=0.1, discount_factor=0.95, epsilon=0.1):
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.q_table = defaultdict(lambda: defaultdict(float))
    
    def state_to_key(self, state):
        """Convert state array to hashable key"""
        return tuple(state)
    
    def get_action(self, state, valid_actions, training=True):
        """Epsilon-greedy action selection"""
        state_key = self.state_to_key(state)
        
        if training and random.random() < self.epsilon:
            return random.choice(valid_actions)
        
        # Choose action with highest Q-value among valid actions
        q_values = [self.q_table[state_key][action] for action in valid_actions]
        max_q = max(q_values)
        best_actions = [action for action, q in zip(valid_actions, q_values) if q == max_q]
        return random.choice(best_actions)
    
    def update(self, state, action, reward, next_state, next_valid_actions, done):
        """Update Q-table using Q-learning update rule"""
        state_key = self.state_to_key(state)
        next_state_key = self.state_to_key(next_state)
        
        if done:
            target = reward
        else:
            next_q_values = [self.q_table[next_state_key][a] for a in next_valid_actions]
            target = reward + self.gamma * max(next_q_values) if next_q_values else reward
        
        current_q = self.q_table[state_key][action]
        self.q_table[state_key][action] = current_q + self.lr * (target - current_q)


class DQNNetwork(nn.Module):
    """
    Deep Q-Network for tic-tac-toe
    """
    
    def __init__(self, input_size=9, hidden_size=128, output_size=9):
        super(DQNNetwork, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, output_size)
    
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class DQNAgent:
    """
    Deep Q-Network agent using neural networks
    """
    
    def __init__(self, learning_rate=0.001, discount_factor=0.95, 
                 epsilon=0.1, epsilon_decay=0.995, epsilon_min=0.01,
                 memory_size=10000, batch_size=32):
        
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.batch_size = batch_size
        
        # Neural networks
        self.q_network = DQNNetwork()
        self.target_network = DQNNetwork()
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)
        
        # Experience replay buffer
        self.memory = deque(maxlen=memory_size)
        
        # Update target network
        self.update_target_network()
    
    def update_target_network(self):
        """Copy weights from main network to target network"""
        self.target_network.load_state_dict(self.q_network.state_dict())
    
    def remember(self, state, action, reward, next_state, done):
        """Store experience in replay buffer"""
        self.memory.append((state, action, reward, next_state, done))
    
    def get_action(self, state, valid_actions, training=True):
        """Epsilon-greedy action selection using neural network"""
        if training and random.random() < self.epsilon:
            return random.choice(valid_actions)
        
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        q_values = self.q_network(state_tensor).squeeze()
        
        # Mask invalid actions by setting their Q-values to negative infinity
        masked_q_values = q_values.clone()
        for i in range(9):
            if i not in valid_actions:
                masked_q_values[i] = float('-inf')
        
        return masked_q_values.argmax().item()
    
    def replay(self):
        """Train the network on a batch of experiences"""
        if len(self.memory) < self.batch_size:
            return
        
        batch = random.sample(self.memory, self.batch_size)
        states = torch.FloatTensor([e[0] for e in batch])
        actions = torch.LongTensor([e[1] for e in batch])
        rewards = torch.FloatTensor([e[2] for e in batch])
        next_states = torch.FloatTensor([e[3] for e in batch])
        dones = torch.BoolTensor([e[4] for e in batch])
        
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1))
        next_q_values = self.target_network(next_states).max(1)[0].detach()
        target_q_values = rewards + (self.gamma * next_q_values * ~dones)
        
        loss = F.mse_loss(current_q_values.squeeze(), target_q_values)
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay


def random_opponent(state, valid_actions):
    """Random opponent for training"""
    return random.choice(valid_actions)


def train_q_learning_agent(episodes=10000):
    """Train Q-Learning agent"""
    env = TicTacToeEnvironment()
    agent = QLearningAgent()
    
    wins = 0
    draws = 0
    losses = 0
    
    for episode in range(episodes):
        state = env.reset()
        done = False
        
        while not done:
            valid_actions = env.get_valid_actions()
            
            if env.current_player == 1:  # Agent's turn
                action = agent.get_action(state, valid_actions)
                next_state, reward, done, _ = env.step(action)
                
                if not done:
                    # Opponent's turn
                    opp_valid_actions = env.get_valid_actions()
                    if opp_valid_actions:
                        opp_action = random_opponent(next_state, opp_valid_actions)
                        next_state, opp_reward, done, _ = env.step(opp_action)
                        reward = -opp_reward if done else 0
                
                agent.update(state, action, reward, next_state, 
                           env.get_valid_actions(), done)
                state = next_state
            
            else:  # Opponent's turn
                action = random_opponent(state, valid_actions)
                state, _, done, _ = env.step(action)
        
        # Track results
        winner = env.check_winner()
        if winner == 1:
            wins += 1
        elif winner == -1:
            losses += 1
        else:
            draws += 1
        
        # Print progress
        if (episode + 1) % 1000 == 0:
            print(f"Episode {episode + 1}: Wins: {wins}, Draws: {draws}, Losses: {losses}")
            wins = draws = losses = 0
    
    return agent


def train_dqn_agent(episodes=10000):
    """Train DQN agent"""
    env = TicTacToeEnvironment()
    agent = DQNAgent()
    
    wins = 0
    draws = 0
    losses = 0
    
    for episode in range(episodes):
        state = env.reset()
        done = False
        
        while not done:
            valid_actions = env.get_valid_actions()
            
            if env.current_player == 1:  # Agent's turn
                action = agent.get_action(state, valid_actions)
                next_state, reward, done, _ = env.step(action)
                
                if not done:
                    # Opponent's turn
                    opp_valid_actions = env.get_valid_actions()
                    if opp_valid_actions:
                        opp_action = random_opponent(next_state, opp_valid_actions)
                        next_state, opp_reward, done, _ = env.step(opp_action)
                        reward = -opp_reward if done else 0
                
                agent.remember(state, action, reward, next_state, done)
                state = next_state
            
            else:  # Opponent's turn
                action = random_opponent(state, valid_actions)
                state, _, done, _ = env.step(action)
        
        # Train the agent
        agent.replay()
        
        # Update target network periodically
        if episode % 100 == 0:
            agent.update_target_network()
        
        # Track results
        winner = env.check_winner()
        if winner == 1:
            wins += 1
        elif winner == -1:
            losses += 1
        else:
            draws += 1
        
        # Print progress
        if (episode + 1) % 1000 == 0:
            print(f"Episode {episode + 1}: Wins: {wins}, Draws: {draws}, Losses: {losses}")
            wins = draws = losses = 0
    
    return agent


def play_against_agent(agent, agent_type="q_learning"):
    """Play a game against the trained agent"""
    env = TicTacToeEnvironment()
    state = env.reset()
    
    print("You are O, Agent is X")
    print("Enter moves as numbers 0-8 corresponding to board positions:")
    print("0 | 1 | 2")
    print("3 | 4 | 5") 
    print("6 | 7 | 8")
    
    while not env.done:
        env.render()
        valid_actions = env.get_valid_actions()
        
        if env.current_player == 1:  # Agent's turn (X)
            print("Agent's turn...")
            if agent_type == "q_learning":
                action = agent.get_action(state, valid_actions, training=False)
            else:  # DQN
                action = agent.get_action(state, valid_actions, training=False)
            
            state, _, done, _ = env.step(action)
            print(f"Agent chose position {action}")
        
        else:  # Human's turn (O)
            print("Your turn!")
            while True:
                try:
                    action = int(input("Enter your move (0-8): "))
                    if action in valid_actions:
                        break
                    else:
                        print("Invalid move! Choose an empty position.")
                except ValueError:
                    print("Please enter a number between 0-8.")
            
            state, _, done, _ = env.step(action)
    
    env.render()
    winner = env.check_winner()
    if winner == 1:
        print("Agent wins!")
    elif winner == -1:
        print("You win!")
    else:
        print("It's a draw!")


if __name__ == "__main__":
    print("Training Q-Learning Agent...")
    q_agent = train_q_learning_agent(5000)
    
    print("\nTraining DQN Agent...")
    dqn_agent = train_dqn_agent(5000)
    
    print("\nChoose an agent to play against:")
    print("1. Q-Learning Agent")
    print("2. DQN Agent")
    
    choice = input("Enter 1 or 2: ")
    if choice == "1":
        play_against_agent(q_agent, "q_learning")
    else:
        play_against_agent(dqn_agent, "dqn")