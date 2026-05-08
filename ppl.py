import os
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset

# ==================== 离线模式 ====================
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# ==================== 设置 ====================
model_name = "EleutherAI/pythia-70m"
device = "cuda" if torch.cuda.is_available() else "cpu"
compression_ratio = 0.8          # 保留最近 80% 的 KV
max_seq_len = 512                # 这里作为分块的最大参考
stride = 256                     # 每次推进的 token 数量 (Chunk size)
data_segment_len = 2048          # 截取文本进行评估的最大长度

local_test_file = "/mnt/d/dataset/validation-00000-of-00001.parquet"

print(f"🚀 使用设备: {device}")

# ==================== 加载模型与分词器 ====================
print("加载模型...")
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float32 if device == "cuda" else torch.float32,
    attn_implementation="eager",  # 💥 新增：强制使用 eager 模式以保留 Attention 分数
).to(device)
model.eval()

tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

# ==================== 加载并选择足够长的文本 (pg-19) ====================
print("加载 pg-19 (validation) ...")
# ⚠️ 注意：如果你本地没有 pg19 数据集，请在运行前临时注释掉文件开头的两行 OFFLINE 环境变量设置
try:
    # 尝试直接加载 pg19
    dataset = load_dataset("deepmind/pg19", split="validation", streaming=True)
except Exception as e:
    print(f"加载失败，请检查网络或离线设置: {e}")
    exit()

text = ""
for sample in dataset:
    candidate = sample["text"].strip()
    # pg-19 的单篇文本非常长，我们直接取第一篇内容足够丰富的文章
    if len(candidate) > 50000:  
        text = candidate
        break

data_segment_len = 2048 

print(f"文本截取中，目标长度: {data_segment_len} tokens...")
inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=data_segment_len)
input_ids = inputs.input_ids.to(device)

print(f"✅ 最终选择的文本 token 长度: {input_ids.size(1)}")

inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=data_segment_len)
input_ids = inputs.input_ids.to(device)

import time

# ==================== 终极防御版 KV Cache 截断工具 (新增 StreamingLLM 支持) ====================
def truncate_kv_cache(past, keep_ratio, sink_size=4):
    """
    sink_size: 保留最开始的几个 Token 作为 Attention Sink (StreamingLLM 的核心)
               如果 sink_size=0，则等价于纯截断 (Truncation)
    """
    if past is None:
        return None
        
    def get_new_len(t):
        if t is not None and isinstance(t, torch.Tensor) and t.dim() >= 3:
            # 确保至少保留 sink_size + 1 个 token，防止切片报错
            return max(sink_size + 1, int(t.size(-2) * keep_ratio))
        return None

    def slice_tensor(t, new_len):
        if t is None: return None
        seq_len = t.size(-2)
        if seq_len <= new_len: return t
        
        if sink_size > 0:
            # 【StreamingLLM 核心逻辑】: 拼接头部的 sink_size 和尾部的 recent_size
            recent_size = new_len - sink_size
            return torch.cat([t[..., :sink_size, :], t[..., -recent_size:, :]], dim=-2)
        else:
            # 【传统截断逻辑】: 只保留尾部
            return t[..., -new_len:, :]

    # 1. 传统 Tuple 嵌套格式
    if isinstance(past, tuple):
        new_len = get_new_len(past[0][0])
        if new_len is None: return past
        return tuple(
            tuple(slice_tensor(p, new_len) for p in layer)
            for layer in past
        )
    
    # 2. 当前环境包含 layers 的 DynamicCache
    try:
        if hasattr(past, 'layers') and isinstance(past.layers, list):
            new_len_computed = False
            new_len = 0
            for layer in past.layers:
                for attr in dir(layer):
                    if attr.startswith('_'): continue
                    try:
                        val = getattr(layer, attr)
                        if isinstance(val, torch.Tensor) and val.dim() >= 3:
                            if not new_len_computed:
                                new_len = get_new_len(val)
                                new_len_computed = True
                            if new_len is not None:
                                setattr(layer, attr, slice_tensor(val, new_len))
                    except Exception:
                        continue
            
            if new_len_computed:
                for attr in dir(past):
                    if 'seen_tokens' in attr.lower() or 'seq_len' in attr.lower():
                        try:
                            if isinstance(getattr(past, attr), int):
                                setattr(past, attr, new_len)
                        except Exception:
                            pass
            return past
    except Exception as e:
        print(f"⚠️ 解析 layers 失败: {e}")

    return past

# ==================== SnapKV 动态压缩算子 ====================
def compress_cache_snapkv(past, attentions, keep_ratio, sink_size=4, local_window=32):
    if past is None or attentions is None:
        return past

    # 1. 获取当前 cache 的序列长度 (安全适配)
    t = None
    if isinstance(past, tuple): 
        t = past[0][0]
    elif hasattr(past, 'layers') and len(past.layers) > 0:
        # 安全遍历一层，寻找 Tensor
        for attr in dir(past.layers[0]):
            if attr.startswith('_'): continue
            try:
                val = getattr(past.layers[0], attr)
                if isinstance(val, torch.Tensor) and val.dim() >= 3:
                    t = val; break
            except Exception: continue
    else:
        # 兜底：安全遍历根对象
        for attr in dir(past):
            if attr.startswith('_'): continue
            try:
                val = getattr(past, attr)
                if isinstance(val, list) and len(val) > 0 and isinstance(val[0], torch.Tensor):
                    t = val[0]; break
            except Exception: continue
            
    if t is None or t.dim() < 3: return past
    
    kv_len = t.size(-2)
    new_len = max(sink_size + 1, int(kv_len * keep_ratio))

    if kv_len <= new_len: return past

    # 2. 计算中间池子需要挑出多少个 token
    k = new_len - sink_size - local_window
    if k <= 0:
        k = 0; local_window = new_len - sink_size

    device = t.device
    sink_idx = torch.arange(0, sink_size, device=device)
    local_idx = torch.arange(kv_len - local_window, kv_len, device=device)

    # 3. 提取 Attention 分数并挑选
    if k > 0:
        last_attn = attentions[-1]
        scores = last_attn.mean(dim=(0, 1, 2))
        
        middle_start, middle_end = sink_size, kv_len - local_window
        middle_scores = scores[middle_start:middle_end]
        
        _, top_k_relative_idx = torch.topk(middle_scores, k)
        top_k_idx = top_k_relative_idx + middle_start
    else:
        top_k_idx = torch.tensor([], dtype=torch.long, device=device)

    # 4. 合并索引并排序 
    keep_indices = torch.cat([sink_idx, top_k_idx, local_idx])
    keep_indices, _ = torch.sort(keep_indices)

    # 5. 执行张量 Gather 截取
    def gather_tensor(tensor):
        if tensor is None: return None
        return torch.index_select(tensor, dim=-2, index=keep_indices)

    if isinstance(past, tuple):
        return tuple(tuple(gather_tensor(p) for p in layer) for layer in past)

    try:
        if hasattr(past, 'layers'):
            for layer in past.layers:
                for attr in dir(layer):
                    if attr.startswith('_'): continue
                    try:
                        val = getattr(layer, attr)
                        if isinstance(val, torch.Tensor) and val.dim() >= 3:
                            setattr(layer, attr, gather_tensor(val))
                    except Exception: continue
            for attr in dir(past):
                if 'seen_tokens' in attr.lower() or 'seq_len' in attr.lower():
                    try:
                        if isinstance(getattr(past, attr), int): setattr(past, attr, new_len)
                    except Exception: pass
    except Exception: pass

    return past

# ==================== PPL 计算函数 ====================
def compute_ppl_with_truncation(model, input_ids, config):
    with torch.no_grad():
        total_loss, total_tokens, past = 0.0, 0, None
        seq_len_total = input_ids.size(1)
        
        for start in range(0, seq_len_total - 1, stride):
            end = min(start + stride, seq_len_total - 1)
            input_chunk, target_chunk = input_ids[:, start:end], input_ids[:, start + 1:end + 1]

            # 开启 output_attentions 以供 SnapKV 评估
            outputs = model(input_chunk, use_cache=True, past_key_values=past, output_attentions=True)
            logits, past = outputs.logits, outputs.past_key_values

            loss = F.cross_entropy(logits.contiguous().view(-1, logits.size(-1)),
                                   target_chunk.contiguous().view(-1), reduction='sum')
            total_loss += loss.item()
            total_tokens += target_chunk.numel()

            if config["ratio"] < 1.0 and past is not None:
                if config["type"] == "snapkv":
                    past = compress_cache_snapkv(past, outputs.attentions, config["ratio"], config["sink"], config.get("local", 32))
                else:
                    past = truncate_kv_cache(past, config["ratio"], config["sink"])

    return torch.exp(torch.tensor(total_loss / total_tokens)).item()

# ==================== 生成速度、FLOPs 与 显存评测 ====================
def benchmark_generation(model, prompt_ids, config, generate_len=128):
    model.eval()
    total_params = sum(p.numel() for p in model.parameters())
    num_layers, hidden_size = model.config.num_hidden_layers, model.config.hidden_size
    prompt_len = prompt_ids.size(1)
    
    prefill_flops = (2 * total_params * prompt_len) + (4 * num_layers * hidden_size * (prompt_len ** 2) / 2)
    total_flops = prefill_flops
    
    if device == "cuda": 
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        
    with torch.no_grad():
        t0 = time.perf_counter()
        outputs = model(prompt_ids, use_cache=True, output_attentions=True)
        past = outputs.past_key_values
        next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1).unsqueeze(0)
        
        if device == "cuda": torch.cuda.synchronize()
        ttft = (time.perf_counter() - t0) * 1000

        decode_times, current_cache_len = [], prompt_len
        
        for _ in range(generate_len - 1):
            if config["ratio"] < 1.0 and past is not None:
                if config["type"] == "snapkv":
                    past = compress_cache_snapkv(past, outputs.attentions, config["ratio"], config["sink"], config.get("local", 32))
                else:
                    past = truncate_kv_cache(past, config["ratio"], config["sink"])
                current_cache_len = max(config["sink"] + 1, int(current_cache_len * config["ratio"]))
            
            step_flops = (2 * total_params) + (4 * num_layers * hidden_size * current_cache_len)
            total_flops += step_flops
            
            t_start = time.perf_counter()
            outputs = model(next_token, use_cache=True, past_key_values=past, output_attentions=True)
            past = outputs.past_key_values
            next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1).unsqueeze(0)
            
            if device == "cuda": torch.cuda.synchronize()
            decode_times.append((time.perf_counter() - t_start) * 1000)
            current_cache_len += 1

        tpot = sum(decode_times) / len(decode_times) if decode_times else 0
        
    return ttft, tpot, 1000.0 / tpot if tpot > 0 else 0, total_flops / (10**9), (total_flops - prefill_flops) / (generate_len - 1) / (10**6), torch.cuda.max_memory_allocated() / (1024 ** 3) if device == "cuda" else 0.0

# ==================== 主实验入口 ====================
methods = {
    "Dense (baseline)": {"ratio": 1.0, "type": "dense", "sink": 0},
    "Truncation-0.8": {"ratio": compression_ratio, "type": "truncation", "sink": 0},
    "StreamingLLM-0.8": {"ratio": compression_ratio, "type": "truncation", "sink": 4},
    "SnapKV-0.8": {"ratio": compression_ratio, "type": "snapkv", "sink": 4, "local": 32},
}

print("\n" + "=" * 50)
print("🚀 开始大作业评测管道 (集齐四大天王)")
print("=" * 50)

results, prompt_for_speed = {}, input_ids[:, :2048]

for name, config in methods.items():
    print(f"\n⏳ 正在评估 [{name}] ...")
    ppl = compute_ppl_with_truncation(model, input_ids, config)
    ttft, tpot, throughput, total_gflops, avg_mflops, peak_mem = benchmark_generation(model, prompt_for_speed, config)
    results[name] = {"PPL": ppl, "TTFT": ttft, "TPOT": tpot, "Tokens/s": throughput, "Tot_GFLOPs": total_gflops, "Avg_MFLOPs": avg_mflops, "Peak_Mem": peak_mem}
    print(f"  ✅ PPL: {ppl:.2f} | TPOT: {tpot:.1f}ms")

print("\n" + "=" * 105)
print(f"📊 最终实验报告 (数据集: pg-19, 压缩率: {compression_ratio})")
print("-" * 105)
for name, m in results.items():
    print(f"{name:<18s} | {m['PPL']:<8.2f} | {m['TTFT']:<10.1f} | {m['TPOT']:<10.1f} | {m['Tokens/s']:<10.1f} | {m['Avg_MFLOPs']:<12.1f} | {m['Peak_Mem']:.3f}")
print("=" * 105)