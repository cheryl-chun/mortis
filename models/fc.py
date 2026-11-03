import torch
import torch.nn as nn
from pathlib import Path

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(224, 384)
    
    def forward(self, inputs):
        outputs = self.fc(inputs)
        return outputs

model = Model()
x = torch.randn(1, 224)
mod = torch.jit.trace(model, x)
output_dir = Path(__file__).resolve().parents[1] / "artifacts"
output_dir.mkdir(parents=True, exist_ok=True)
mod.save(str(output_dir / "model.pt"))
