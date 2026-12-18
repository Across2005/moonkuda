import gguf
p = r"E:/model/_snapshots/conanfans/Qwen3.8-0.8B-Distill/Qwen3.8-0.8B-Distill-Q8_0.gguf"
r = gguf.GGUFReader(p)
targets = ("ssm_conv1d","ssm_a","ssm_dt","ssm_norm","ssm_beta","ssm_out","attn_qkv_gate","ssm_alpha")
for t in r.tensors:
    name = t.name
    part = name.split(".")
    if part[0] == "blk" and part[1] in ("0","1") and any(x in name for x in targets):
        print(name, t.tensor_type, list(t.shape))
