import torch
import numpy as np
from bolt_env import BoltRunnerEnv
from ppo_agent import PPOAgent
from visuals import Visuals
import time

def train():
    # 1. Init Environment and Agent
    env = BoltRunnerEnv(render_mode="human")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    
    # Hyperparameters optimized for Continuous Control
    agent = PPOAgent(state_dim, action_dim, lr=0.0003, gamma=0.99, K_epochs=10)
    
    # 2. Init Visuals
    viz = Visuals()
    
    # Training Loop
    max_episodes = 5000
    update_timestep = 2000      # Update policy every 2000 steps
    time_step = 0
    
    print("👟 PROJECT BOLT: Training Initiated...")
    
    for episode in range(1, max_episodes + 1):
        state, _ = env.reset()
        ep_reward = 0
        done = False
        
        while not done:
            time_step += 1
            
            # --- AI DECISION ---
            # 1. Agent observes state -> picks action (with randomness/exploration built into PPO)
            action, log_prob = agent.select_action(state)
            
            # 2. Physics Step
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            # 3. Store Data for Learning
            agent.store_transition(state, action, log_prob, reward, done)
            
            # 4. Learning Update (PPO)
            if time_step % update_timestep == 0:
                print(f"🧠 LEARNING UPDATE [Step {time_step}]")
                agent.update()
            
            # 5. Rendering
            # Removed obsolete update_environment call
            is_running = viz.render(env, info, episode, ep_reward)
            if not is_running:
                env.close()
                return
            
            state = next_state
            ep_reward += reward
            
        print(f"Episode {episode} | Reward: {ep_reward:.2f} | Dist: {info['distance']:.2f}m")
        
        if episode % 50 == 0:
            agent.save(f"bolt_ppo_{episode}.pth")

if __name__ == "__main__":
    train()