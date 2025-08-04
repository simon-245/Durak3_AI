import gymnasium as gym
from gymnasium import spaces
import numpy as np

class DurakEnv(gym.Env):
    def __init__(self):
        super().__init__()
        self.observation_space = spaces.Box(low=0, high=14, shape=(79,), dtype=np.float32)
        self.action_space = spaces.Discrete(38)
        self.state = None
        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.state = [6, 0, 1, 0, 7, 1, 1, 1, 8, 2, 0, 2, 9, 3, 1, 3, 10, 0, 0, 4,
                      11, 1, 1, 5, 1, 6, 1, 7, 0, 0, 0, 0, 1, 9, 1, 11, 6, 0, 0, 0,
                      7, 1, 1, 1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 4, 0, 0, 0, 5,
                      20, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        return np.array(self.state, dtype=np.float32), {}

    def step(self, action):
        reward = 0.0
        done = False
        truncated = False

        # Check if the action is valid (e.g., playing a card that is playable)
        if action < 6:  # Assume actions 0-5 are card plays
            if self.state[2 + action * 4] == 1:  # Playable card
                self.state[2 + action * 4] = 0  # Mark as played
                reward = 1.0  # Positive reward for valid move
            else:
                reward = -1.0  # Negative reward for invalid move
        elif action == 36:  # Assume action 36 is a pass
            if not any(self.state[2:26:4]):  # No playable cards
                reward = 0.5  # Small reward for valid pass
            else:
                reward = -1.0  # Penalty for passing when cards are playable
        else:
            reward = -1.0  # Penalty for other invalid actions

        return np.array(self.state, dtype=np.float32), reward, done, truncated, {}

    def get_action_mask(self):  # Kept for reference, but not used
        mask = [False] * 38
        for i in range(6):
            if self.state[2 + i * 4] == 1:
                mask[i] = True
        if not any(mask[:6]):
            mask[36] = True
        return np.array(mask, dtype=np.bool_)