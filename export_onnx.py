import torch
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy

# Load the trained model
model_path = "ppo_durak_trained.zip"
model = PPO.load(model_path)

# Get the policy
policy = model.policy

# Define a module to extract the raw actor logits
class ActorLogitsExtractor(torch.nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.policy = policy  # Use the full policy for tracing
        # Store the action network for direct access to logits
        self.action_net = policy.action_net

    def forward(self, x):
        # Extract features and get raw logits before distribution
        with torch.no_grad():  # Avoid gradient computation during tracing
            features = self.policy.extract_features(x)
            action_logits = self.action_net(features)  # Raw logits from action network
            print(f"Action logits: {action_logits}, shape: {action_logits.shape}")  # Debug the logits
        return action_logits

# Create the actor module
actor_module = ActorLogitsExtractor(policy)

# Prepare dummy input (match your observation space shape: 79,)
dummy_input = torch.zeros((1, 79), dtype=torch.float32)  # Batch size of 1, 79 features

# Export to ONNX
torch.onnx.export(
    actor_module,
    dummy_input,
    "ppo_durak.onnx",
    opset_version=9,  # Lowered to ensure broader compatibility
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    do_constant_folding=False  # Disable to avoid unsupported optimizations
)

print("Model exported to ppo_durak.onnx")