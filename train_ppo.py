from stable_baselines3 import PPO
import torch.nn as nn
import gymnasium as gym

# Import your custom environment
from durak_env import DurakEnv  # Adjust the import path if necessary

# Define a custom feature extractor for the policy
class CustomFeatureExtractor(nn.Module):
    def __init__(self, observation_space):
        super().__init__()
        # Ensure input size matches observation_space.shape[0] (79)
        self.network = nn.Sequential(
            nn.Linear(observation_space.shape[0], 128),  # Dynamic input size
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU()
        )
	
	@property
    def features_dim(self):
        return 64

    def forward(self, obs):
        return self.network(obs)

# Configure the policy
policy_kwargs = dict(
    features_extractor_class=CustomFeatureExtractor,
    features_extractor_kwargs=dict(),
)

# Create a single environment instance
env = DurakEnv()

# Initialize and train the model
model = PPO(
    policy="MlpPolicy",
    env=env,
    policy_kwargs=policy_kwargs,
    verbose=1
)
model.learn(total_timesteps=100000)
model.save("ppo_durak_trained")