"""Runs only inside an offline CPU namespace. No labels or host directories."""
import struct
import sys
import numpy as np
import torch


def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    inputs = np.load("/input/images.npy", allow_pickle=False)
    model = torch.jit.load("/input/model.ts", map_location="cpu").eval()
    params = sum(p.numel() for p in model.parameters())
    pred = bytearray()
    with torch.inference_mode():
        for i in range(0, len(inputs), 128):
            x = torch.from_numpy(inputs[i:i+128]).permute(0, 3, 1, 2).float().div_(255)
            y = model(x)
            if (not isinstance(y, torch.Tensor) or y.shape != (len(x), 100)
                    or y.dtype != torch.float32 or not torch.isfinite(y).all()):
                raise ValueError("logits")
            pred.extend(y.argmax(1).to(torch.uint8).contiguous().numpy().tobytes())
    sys.stdout.buffer.write(struct.pack("<Q", params) + pred)
    sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
