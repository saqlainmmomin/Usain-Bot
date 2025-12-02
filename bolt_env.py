import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.envs.box2d.bipedal_walker import BipedalWalker
from Box2D.b2 import (edgeShape, circleShape, fixtureDef, polygonShape, revoluteJointDef, contactListener)

class BoltRunnerEnv(BipedalWalker):
    """
    A modified BipedalWalker optimized for SPRINTING.
    - Higher torque limits (stronger muscles)
    - Modified reward function (heavily incentivizes forward velocity)
    - Track distance measuring
    """
    def __init__(self, render_mode="human"):
        super().__init__(render_mode=render_mode)
        self.hardcore = False
        
        # --- USAIN BOLT MODS ---
        # Increase leg power
        self.MOTORS_TORQUE = 120  # Default is 80
        self.SPEED_HIP = 6        # Default is 4
        self.SPEED_KNEE = 8       # Default is 6
        
        # Track stats
        self.distance_run = 0
        self.time_elapsed = 0
        self.bolt_record_speed = 100 / 9.58  # m/s (~10.43)
        self.max_x = 0

    def step(self, action):
        # Apply standard physics step
        state, reward, terminated, truncated, info = super().step(action)
        
        # --- CUSTOM REWARD ENGINEERING ---
        # The default reward punishes energy usage too much. 
        # Bolt doesn't care about energy; he cares about SPEED.
        
        # Extract forward speed from the hull (main body)
        hull = self.hull
        x_vel = hull.linearVelocity.x
        
        # 1. Massive Reward for Speed (Exponential)
        # If running near Bolt speeds, reward explodes
        speed_reward = x_vel * 1.5
        if x_vel > 8: 
            speed_reward *= 2.0  # Turbo bonus
            
        # 2. Penalty for head instability (don't wobble)
        stability_penalty = 0.1 * abs(hull.angularVelocity)
        
        # 3. Survival Bonus (staying upright)
        survival_bonus = 0.1
        
        # Overwrite standard reward
        reward = speed_reward + survival_bonus - stability_penalty
        
        # Fail if fell over (hull angle too extreme)
        if hull.angle > 1.0 or hull.angle < -1.0:
            reward -= 100
            terminated = True
            
        # Update distance
        self.distance_run = hull.position.x
        self.max_x = max(self.max_x, self.distance_run)
        self.time_elapsed += 1.0 / 50.0  # 50FPS default
        
        # Info for the UI
        info['distance'] = self.distance_run
        info['speed'] = x_vel
        info['time'] = self.time_elapsed
        info['is_bolt_pace'] = x_vel >= self.bolt_record_speed
        
        return state, reward, terminated, truncated, info

    def reset(self, **kwargs):
        self.distance_run = 0
        self.time_elapsed = 0
        self.max_x = 0
        return super().reset(**kwargs)