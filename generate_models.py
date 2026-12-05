"""
generate_models.py MODEL [--pretrained] [--out DIR]
  MODEL: resnet101 | vit_b16 | whisper_tiny | moonshine_tiny
Exports the model to linalg-on-tensors MLIR for lower_to_c.py and writes the inputs + PyTorch reference logits:
  MODEL.mlir   input_MODEL.bin (fp32 first input)   [ids_MODEL.bin (int64 decoder ids, ASR models)]   ref_MODEL.bin (fp32 logits)

Without --pretrained the weights are random (fine for checking that the pipeline lowers and is numerically right;
ResNet BN statistics are calibrated and the ViT head is randomised so activations/logits are non-trivial).
With --pretrained the real checkpoints are downloaded (needs internet):
  resnet101 = torchvision IMAGENET1K_V2, vit_b16 = torchvision IMAGENET1K_V1,
  whisper_tiny = openai/whisper-tiny, moonshine_tiny = UsefulSensors/moonshine-tiny
  pip install torch torchvision transformers numpy  +  the torch-mlir wheel you already use
"""
import argparse, os, sys
import numpy as np
import torch
from torch_mlir import fx

ap = argparse.ArgumentParser()
ap.add_argument("model", choices=["resnet101", "vit_b16", "whisper_tiny", "moonshine_tiny"])
ap.add_argument("--pretrained", action="store_true")
ap.add_argument("--out", default=".")
a = ap.parse_args()
name = a.model
torch.manual_seed(0)

# HF's packed-sequence detection builds a data-independent mask with a cumsum (-> tm_tensor.scan, which no
# lowering path here supports); with static shapes it is not needed.
try:
    import transformers.masking_utils as _mu
    _mu.find_packed_sequence_indices = lambda *x, **k: None
except Exception as e:
    print("note: could not patch masking_utils:", e)


def persist_buffers(model):
    """torch-mlir's fx importer cannot map non-persistent buffers (rotary inv_freq, ...): make them persistent."""
    for mod in model.modules():
        mod._non_persistent_buffers_set = set()


class Wrap(torch.nn.Module):
    def __init__(self, m, fn):
        super().__init__(); self.m = m; self.fn = fn
    def forward(self, *x):
        return self.fn(self.m, *x)


if name == "resnet101":
    import torchvision.models as tvm
    m = tvm.resnet101(weights=tvm.ResNet101_Weights.IMAGENET1K_V2 if a.pretrained else None)
    if not a.pretrained:       # random weights + default BN stats blow activations up beyond fp16: calibrate BN on noise
        for mod in m.modules():
            if isinstance(mod, torch.nn.BatchNorm2d):
                mod.reset_running_stats(); mod.momentum = None
        m.train()
        with torch.no_grad():
            for _ in range(6):
                m(torch.randn(2, 3, 224, 224))
    m.eval()
    args = (torch.randn(1, 3, 224, 224),)
elif name == "vit_b16":
    import torchvision.models as tvm
    m = tvm.vit_b_16(weights=tvm.ViT_B_16_Weights.IMAGENET1K_V1 if a.pretrained else None).eval()
    if not a.pretrained:       # torchvision zero-inits the head -> all-zero logits
        torch.nn.init.normal_(m.heads.head.weight, std=0.05)
        torch.nn.init.normal_(m.heads.head.bias, std=0.05)
    args = (torch.randn(1, 3, 224, 224),)
elif name == "whisper_tiny":
    from transformers import WhisperConfig, WhisperForConditionalGeneration
    if a.pretrained:
        hf = WhisperForConditionalGeneration.from_pretrained("openai/whisper-tiny", attn_implementation="eager").eval()
    else:
        cfg = WhisperConfig(d_model=384, encoder_layers=4, decoder_layers=4, encoder_attention_heads=6,
                            decoder_attention_heads=6, encoder_ffn_dim=1536, decoder_ffn_dim=1536, vocab_size=51865)
        cfg._attn_implementation = "eager"
        hf = WhisperForConditionalGeneration(cfg).eval()
    persist_buffers(hf)
    m = Wrap(hf, lambda mm, f, d: mm(input_features=f, decoder_input_ids=d, use_cache=False).logits)
    args = (torch.randn(1, 80, 3000), torch.tensor([[50258, 50259, 50359, 50363]]))
else:
    from transformers import MoonshineConfig, MoonshineForConditionalGeneration
    if a.pretrained:
        hf = MoonshineForConditionalGeneration.from_pretrained("UsefulSensors/moonshine-tiny", attn_implementation="eager").eval()
    else:
        cfg = MoonshineConfig(hidden_size=288, intermediate_size=1152, encoder_num_hidden_layers=6,
                              decoder_num_hidden_layers=6, encoder_num_attention_heads=8, decoder_num_attention_heads=8,
                              encoder_num_key_value_heads=8, decoder_num_key_value_heads=8, vocab_size=32768)
        cfg._attn_implementation = "eager"
        hf = MoonshineForConditionalGeneration(cfg).eval()
    persist_buffers(hf)
    m = Wrap(hf, lambda mm, x, d: mm(input_values=x, decoder_input_ids=d, use_cache=False).logits)
    args = (torch.randn(1, 16000), torch.tensor([[1, 5, 9, 12]]))

os.makedirs(a.out, exist_ok=True)
P = lambda f: os.path.join(a.out, f)
with torch.no_grad():
    y = m(*args)
    print(name, "logits", tuple(y.shape))
    args[0].numpy().astype(np.float32).tofile(P(f"input_{name}.bin"))
    if len(args) > 1:
        args[1].numpy().astype(np.int64).tofile(P(f"ids_{name}.bin"))
    y.numpy().astype(np.float32).tofile(P(f"ref_{name}.bin"))
    mod = fx.export_and_import(m, *args, output_type="linalg-on-tensors")
open(P(f"{name}.mlir"), "w").write(str(mod))
print("wrote", P(f"{name}.mlir"))
