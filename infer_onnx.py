import numpy as np
import onnxruntime as ort
import json

model_path = "C:/Python-prj/ppo_durak.onnx"
session = ort.InferenceSession(model_path)

with open("C:/Python-prj/state.json", "r") as f:
    data = json.load(f)
state = np.array(data["state"], dtype=np.float32).reshape(1, 79)
print(f"Input shape: {state.shape}")

input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name
print(f"Model input name: {input_name}, shape: {session.get_inputs()[0].shape}")
print(f"Model output name: {output_name}, shape: {session.get_outputs()[0].shape}")
result = session.run([output_name], {input_name: state})[0]
print(f"Result shape: {result.shape}")
print(f"Result values: {result}")
if result.shape == (1,):
    action = int(result[0])  # Use the integer output directly
else:
    action = np.argmax(result, axis=1)[0] if result.ndim > 1 else np.argmax(result)

with open("C:/Python-prj/action.json", "w") as f:
    json.dump({"action": int(action)}, f)

print(f"Inferred action: {action}")