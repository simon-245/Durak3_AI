# test_env.py in C:\Python-prj
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from gymnasium.utils import seeding

class DurakEnv(gym.Env):
    def __init__(self):
        super(DurakEnv, self).__init__()
        self.action_space = spaces.Discrete(38)
        self.observation_space = spaces.Box(low=0, high=1, shape=(79,), dtype=np.float32)
        self.player_hand = np.full(36, -1, dtype=np.int32)
        self.ai_hand_size = 6
        self.table_cards = np.full(36, -1, dtype=np.int32)
        self.trump_suit = 0
        self.deck_count = 24
        self.is_attacking = True
        self._np_random = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._np_random, seed = seeding.np_random(seed)
        self.player_hand = np.full(36, -1, dtype=np.int32)
        self.player_hand[:6] = self._np_random.choice(36, 6, replace=False)
        self.ai_hand_size = 6
        self.table_cards.fill(-1)
        self.trump_suit = self._np_random.integers(0, 4)
        self.deck_count = 24
        self.is_attacking = True
        obs = self._get_observation()
        return obs, {}

    def _get_observation(self):
        obs = np.zeros(79, dtype=np.float32)
        obs[:36] = (self.player_hand >= 0).astype(np.float32)
        obs[36] = min(self.ai_hand_size / 6.0, 1.0)
        obs[37:73] = (self.table_cards >= 0).astype(np.float32)
        obs[73 + self.trump_suit] = 1.0
        obs[77] = min(self.deck_count / 24.0, 1.0)
        obs[78] = 1.0 if self.is_attacking else 0.0
        return obs

    def get_action_mask(self):
        mask = np.zeros(38, dtype=np.int8)
        for i in range(36):
            if self.player_hand[i] >= 0:
                mask[i] = 1
        if not self.is_attacking and np.any(self.table_cards >= 0):
            mask[36] = 1
            mask[37] = 1
        elif self.is_attacking and np.any(self.table_cards < 0):
            mask[36] = 1
        return mask

    def step(self, action):
        reward = 0.0
        done = False
        if action < 36:
            if self.is_attacking and np.any(self.player_hand == action):
                self.table_cards[action] = action
                self.player_hand[self.player_hand == action] = -1
                self.is_attacking = False
            elif not self.is_attacking and np.any(self.player_hand == action):
                self.table_cards[action] = -1
                self.player_hand[self.player_hand == action] = -1
        elif action == 36:
            self.is_attacking = not self.is_attacking
        elif action == 37:
            self.table_cards.fill(-1)
        if np.all(self.player_hand == -1) or self.deck_count == 0:
            done = True
            reward = 1.0 if self.ai_hand_size == 0 else -1.0
        return self._get_observation(), reward, done, False, {"action_mask": self.get_action_mask()}

    def render(self):
        pass

    def close(self):
        pass

gym.envs.registration.register(
    id="DurakEnv-v0",
    entry_point=__name__ + ":DurakEnv",
)

env = gym.make("DurakEnv-v0")
print("Environment created:", env)