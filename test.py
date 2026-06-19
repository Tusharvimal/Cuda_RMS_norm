import torch
import rms_norm as F
from torch.nn import RMSNorm
import torch.utils.benchmark as benchmark

def rms_norm_torch(input):
    rms = torch.sqrt((1e-6) + torch.mean(torch.square(input), dim = (-1), keepdim=True))
    # print(rms.shape, rms)
    out = input / rms
    return out

x = torch.randn(512,32,256, device='cuda');

out_custom = F.rms_norm(x, 512, 32, 256)

t0 = benchmark.Timer(
    stmt='F.rms_norm(x, 512, 32, 256)',
    globals = {"x":x,"F":F}
)

t1 = benchmark.Timer(
    stmt='rms_norm_torch(x)',
    globals = {"x":x, "rms_norm_torch": rms_norm_torch}
)

rms_norm_builtin = torch.nn.RMSNorm(256, eps=1e-6, device='cuda')

out_ref = rms_norm_builtin(x)
print('Results Match:', torch.allclose(out_custom, out_ref))

t2 = benchmark.Timer(
    stmt='rms_norm_builtin(x)',
    globals={"x": x, "rms_norm_builtin": rms_norm_builtin}
)

out_ref_torch = rms_norm_torch(x)
print('Results Match (vs unfused):', torch.allclose(out_custom, out_ref_torch))

out_ref_builtin = rms_norm_builtin(x)
print('Results Match (vs builtin):', torch.allclose(out_custom, out_ref_builtin))

print("F.rms_norm (custom):", t0.timeit(100))
print("rms_norm_torch (unfused):", t1.timeit(100))
print("rms_norm_builtin (PyTorch):", t2.timeit(100))

