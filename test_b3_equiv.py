# test_b3_equiv.py
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path("born_b3/src").resolve()))
from d16_complex import D16ComplexTensor

torch.manual_seed(0)
base = D16ComplexTensor.random_polar((2, 8, 256), std=0.5, normal=True, dtype=torch.float64)
targets = torch.randint(0, 256, (2, 8))

# Вариант A: явный гамильтонов квадрат z.square() + стандартный Born
x1, y1 = base.x.clone().requires_grad_(True), base.y.clone().requires_grad_(True)
z1 = D16ComplexTensor(x1, y1, base.rotation.clone())
a1 = z1.square()
lp1 = a1.born_log_probabilities(temperature=1.0)
ce1 = a1.born_cross_entropy(targets)
ce1.x.backward()

# Вариант B: удвоение log_power (amplitude_power=2)
x2, y2 = base.x.clone().requires_grad_(True), base.y.clone().requires_grad_(True)
z2 = D16ComplexTensor(x2, y2, base.rotation.clone())
lp2 = z2.born_log_probabilities(temperature=1.0, amplitude_power=2)
ce2 = z2.born_cross_entropy(targets, amplitude_power=2)
ce2.x.backward()

print("max |log_p diff|:", float((lp1 - lp2).abs().max()))
print("max |ce diff|:   ", float((ce1.x - ce2.x).abs()))
print("max |gx diff|:   ", float((x1.grad - x2.grad).abs().max()))
print("max |gy diff|:   ", float((y1.grad - y2.grad).abs().max()))
assert torch.allclose(lp1, lp2, atol=1e-12, rtol=1e-12)
assert torch.allclose(x1.grad, x2.grad, atol=1e-10, rtol=1e-10)
assert torch.allclose(y1.grad, y2.grad, atol=1e-10, rtol=1e-10)
print("OK: exact forward & backward equivalence verified.")