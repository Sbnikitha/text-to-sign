"""Benchmark all 4 ONNX models: Torch CPU, Torch GPU (if any), ORT CPU. Warmup 5 / runs 30."""
import sys, time, json
sys.path.insert(0, '.')
import numpy as np, torch
import onnxruntime as ort
from pathlib import Path

ROOT = Path('.')
NAMES = ["gloss_one_step", "pose_encode", "pose_one_step", "pose_to_rgb"]
WARM, RUNS = 5, 30

def bench(fn, runs=RUNS, warm=WARM):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter(); fn(); ts.append((time.perf_counter() - t0) * 1000)
    a = np.asarray(ts)
    return float(a.mean()), float(np.percentile(a, 50)), float(np.percentile(a, 95))

results = {}
for n in NAMES:
    p = ROOT / "npu_package" / f"{n}.onnx"
    sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
    inputs = [(i.name, [d if isinstance(d, int) and d > 0 else 1 for d in i.shape], i.type) for i in sess.get_inputs()]
    print(n, inputs, "out", [(o.name, o.shape) for o in sess.get_outputs()])
    rng = np.random.default_rng(0)
    feeds = {}
    for name, shape, typ in inputs:
        if "int64" in typ:
            feeds[name] = rng.integers(0, 32, size=shape, dtype=np.int64)
        else:
            feeds[name] = rng.standard_normal(shape).astype(np.float32)
    m, p50, p95 = bench(lambda: sess.run(None, feeds))
    results[n] = {"ort_cpu": [m, p50, p95], "inputs": [(a, b) for a, b, _ in inputs]}
    print("  ORT CPU", results[n]["ort_cpu"])

# Torch: load each checkpoint model via npu_wrappers where possible
try:
    from src.npu_wrappers import GlossOneStep, PoseEncode, PoseOneStep
    from src.pose_to_rgb import PoseToRGB
    ck = {}
    for n in NAMES:
        ck[n] = torch.load(ROOT / "checkpoints" / {"gloss_one_step": "gloss_transformer.pt", "pose_encode": "progressive_pose.pt", "pose_one_step": "progressive_pose.pt", "pose_to_rgb": "pose_to_rgb.pt"}[n], map_location="cpu", weights_only=False)
    devs = [("torch_cpu", torch.device("cpu"))]
    if torch.cuda.is_available():
        devs.append(("torch_gpu", torch.device("cuda")))
    models = {}
    import src.gloss_transformer as gt, src.progressive_transformer as pt
    for devname, dev in devs:
        print(devname, dev)
        # gloss
        try:
            gm = gt.GlossTransformer(len(ck["gloss_one_step"]["source_vocab"]["itos"]), len(ck["gloss_one_step"]["target_vocab"]["itos"]), **ck["gloss_one_step"]["model_kwargs"]); gm.load_state_dict(ck["gloss_one_step"]["model_state"]); gm.eval().to(dev)
            w = GlossOneStep(gm, src_len=32, ys_len=8).to(dev).eval()
            src_ids = torch.randint(0, 32, (1, 32), dtype=torch.long, device=dev)
            ys = torch.randint(0, 180, (1, 8), dtype=torch.long, device=dev)
            with torch.no_grad():
                print(" gloss", bench(lambda: w(src_ids, ys)))
        except Exception as e:
            print(" gloss ERR", e)
        try:
            pm = pt.ProgressiveTransformer(len(ck["pose_encode"]["text_vocab"]["itos"]), **ck["pose_encode"]["model_kwargs"]); pm.load_state_dict(ck["pose_encode"]["model_state"]); pm.eval().to(dev)
            we = PoseEncode(pm, tok_len=48).to(dev).eval()
            ws = PoseOneStep(pm, hist=16).to(dev).eval()
            toks = torch.randint(0, 1000, (1, 48), dtype=torch.long, device=dev)
            hist = torch.randn(1, 16, 274, device=dev)
            with torch.no_grad():
                print(" pose_encode", bench(lambda: we(toks)))
                mem = we(toks)
                print(" pose_one_step", bench(lambda: ws(mem, hist)))
        except Exception as e:
            print(" pose ERR", e)
        try:
            g = PoseToRGB(in_ch=6); g.load_state_dict(ck["pose_to_rgb"]["G"]); g.eval().to(dev)
            x = torch.randn(1, 6, 256, 256, device=dev)
            with torch.no_grad():
                print(" pose_to_rgb", bench(lambda: g(x)))
        except Exception as e:
            print(" rgb ERR", e)
except Exception as e:
    print("torch bench ERR", e)

Path("outputs/cpu_gpu_ort_bench.json").write_text(json.dumps(results, indent=1, default=str))
print("wrote outputs/cpu_gpu_ort_bench.json")
