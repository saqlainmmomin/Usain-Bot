import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
import numpy as np

class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super(ActorCritic, self).__init__()
        
        # CRITIC: Estimates Value (V) of the state
        # "How good is it to be in this position?"
        self.critic = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
        
        # ACTOR: Decides action (Mean and Std Dev)
        # "How much force should I apply to my legs?"
        self.actor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh()
        )
        
        # Output layers for Mean (mu) and Log Standard Deviation (sigma)
        self.actor_mean = nn.Linear(hidden_dim, action_dim)
        self.actor_log_std = nn.Parameter(torch.zeros(1, action_dim))

    def forward(self):
        raise NotImplementedError
    
    def get_value(self, state):
        return self.critic(state)
        
    def get_action_distribution(self, state):
        action_features = self.actor(state)
        action_mean = self.actor_mean(action_features)
        action_log_std = self.actor_log_std.expand_as(action_mean)
        action_std = torch.exp(action_log_std)
        
        return Normal(action_mean, action_std)

    def act(self, state):
        dist = self.get_action_distribution(state)
        action = dist.sample()
        action_log_prob = dist.log_prob(action).sum(dim=-1)
        
        return action, action_log_prob
    
    def evaluate(self, state, action):
        dist = self.get_action_distribution(state)
        action_log_probs = dist.log_prob(action).sum(dim=-1)
        dist_entropy = dist.entropy().sum(dim=-1)
        state_values = self.critic(state)
        
        return action_log_probs, state_values, dist_entropy

class PPOAgent:
    def __init__(self, state_dim, action_dim, lr=3e-4, gamma=0.99, K_epochs=10, eps_clip=0.2):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"PPO running on: {self.device}")
        
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs
        
        self.policy = ActorCritic(state_dim, action_dim).to(self.device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()
        
        # Memory buffer
        self.buffer_states = []
        self.buffer_actions = []
        self.buffer_logprobs = []
        self.buffer_rewards = []
        self.buffer_is_terminals = []

    def select_action(self, state):
        with torch.no_grad():
            state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            action, action_log_prob = self.policy.act(state)
            
        action = action.cpu().numpy()[0]
        return action, action_log_prob.item()

    def store_transition(self, state, action, log_prob, reward, done):
        self.buffer_states.append(torch.FloatTensor(state))
        self.buffer_actions.append(torch.FloatTensor(action))
        self.buffer_logprobs.append(torch.FloatTensor([log_prob]))
        self.buffer_rewards.append(reward)
        self.buffer_is_terminals.append(done)

    def update(self):
        # 1. Monte Carlo Estimate of Returns
        rewards = []
        discounted_reward = 0
        for reward, is_terminal in zip(reversed(self.buffer_rewards), reversed(self.buffer_is_terminals)):
            if is_terminal:
                discounted_reward = 0
            discounted_reward = reward + (self.gamma * discounted_reward)
            rewards.insert(0, discounted_reward)
            
        # Normalize rewards
        rewards = torch.tensor(rewards, dtype=torch.float32).to(self.device)
        rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-7)
        
        # Convert buffer to tensors
        old_states = torch.stack(self.buffer_states).to(self.device)
        old_actions = torch.stack(self.buffer_actions).to(self.device)
        old_logprobs = torch.stack(self.buffer_logprobs).to(self.device).detach().squeeze()
        
        # 2. PPO Update Loop
        for _ in range(self.K_epochs):
            # Evaluate old actions and values
            logprobs, state_values, dist_entropy = self.policy.evaluate(old_states, old_actions)
            state_values = torch.squeeze(state_values)
            
            # Ratio (pi_theta / pi_theta_old)
            ratios = torch.exp(logprobs - old_logprobs)
            
            # Surrogate Loss
            advantages = rewards - state_values.detach()
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1-self.eps_clip, 1+self.eps_clip) * advantages
            
            # Final Loss (Actor Loss + Critic Loss - Entropy Bonus)
            loss = -torch.min(surr1, surr2) + 0.5 * self.loss_fn(state_values, rewards) - 0.01 * dist_entropy
            
            # Gradient Step
            self.optimizer.zero_grad()
            loss.mean().backward()
            self.optimizer.step()
            
        # Clear buffer
        self.clear_buffer()

    def clear_buffer(self):
        del self.buffer_states[:]
        del self.buffer_actions[:]
        del self.buffer_logprobs[:]
        del self.buffer_rewards[:]
        del self.buffer_is_terminals[:]

    def save(self, path):
        torch.save(self.policy.state_dict(), path)

    def load(self, path):
        self.policy.load_state_dict(torch.load(path, map_location=self.device))