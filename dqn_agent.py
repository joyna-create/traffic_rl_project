# dqn_agent.py
import random
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

class DQN(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim)
        )
    def forward(self, x):
        return self.net(x)

class DQNAgent:
    def __init__(self, state_dim=4, action_dim=2, device=None):
        self.state_dim = state_dim
        self.action_dim = action_dim

        self.memory = deque(maxlen=5000)
        self.gamma = 0.95
        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.995
        self.batch_size = 64
        self.lr = 1e-3

        self.device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))

        self.model = DQN(self.state_dim, self.action_dim).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.lr)
        self.loss_fn = nn.MSELoss()

    def remember(self, s, a, r, s2, done):
        # store raw numpy states; convert during training
        self.memory.append((s, a, r, s2, done))

    def act(self, state):
        if random.random() < self.epsilon:
            return random.randrange(self.action_dim)
        state_t = torch.FloatTensor(state).to(self.device)
        with torch.no_grad():
            q = self.model(state_t)
        return int(torch.argmax(q).item())

    def train_step(self):
        if len(self.memory) < self.batch_size:
            return
        batch = random.sample(self.memory, self.batch_size)
        states = torch.FloatTensor([b[0] for b in batch]).to(self.device)        # (B, state_dim)
        actions = torch.LongTensor([b[1] for b in batch]).to(self.device)        # (B,)
        rewards = torch.FloatTensor([b[2] for b in batch]).to(self.device)       # (B,)
        next_states = torch.FloatTensor([b[3] for b in batch]).to(self.device)   # (B, state_dim)
        dones = torch.FloatTensor([1.0 if b[4] else 0.0 for b in batch]).to(self.device)  # (B,)

        # current Q(s,a)
        q_values = self.model(states)                       # (B, action_dim)
        q_selected = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)  # (B,)

        # target: r + gamma * max_a' Q(s', a') * (1 - done)
        with torch.no_grad():
            q_next = self.model(next_states).max(1)[0]     # (B,)
            q_target = rewards + self.gamma * q_next * (1 - dones)

        loss = self.loss_fn(q_selected, q_target)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # epsilon decay
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    def save(self, path="model.pth"):
        torch.save(self.model.state_dict(), path)

    def load(self, path="model.pth"):
        self.model.load_state_dict(torch.load(path, map_location=self.device))