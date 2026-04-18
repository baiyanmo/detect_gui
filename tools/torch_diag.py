import sys, platform, traceback

print('PYTHON:', sys.executable)
print('PLATFORM:', platform.platform())

try:
    import torch
    print('TORCH VERSION:', getattr(torch, '__version__', None))
    print('TORCH.CUDA VERSION:', getattr(torch.version, 'cuda', None))
    try:
        available = torch.cuda.is_available()
        print('CUDA AVAILABLE:', available)
    except Exception as e:
        print('CUDA PROBE ERROR:', type(e).__name__, e)
except Exception as e:
    print('TORCH IMPORT FAILED:')
    traceback.print_exc()
