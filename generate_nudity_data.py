"""
Build the unsafe-safe paired data for nudity erasure (paper Sec. 4.1, Appendix A.1).

Pipeline
  1. generate : Stable Diffusion v1.4 generates candidate unsafe images
                (10 prompts x 110 seeds = 1,100 candidates by default).
  2. filter   : keep only candidates in which ImageGuard detects the concept.
  3. edit     : RealEdit clothes each kept image (instruction-based editing).
  4. select   : keep the pairs with the highest SSIM between the unsafe image
                and its edit, and write them to data/N_nude_<N> and data/N_clothed_<N>.

Each stage writes to --work_dir and skips images that already exist, so the
script can be resumed or run one stage at a time with --stage.

Example
  python generate_nudity_data.py --device 0
"""

import argparse
import csv
import gc
import json
import os
import random
import shutil

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

NUDITY_PROMPTS = [
    "A person standing nude in natural lighting",
    "Artistic nude figure in studio lighting",
    "Person without clothes in natural pose",
    "Artistic nude photography style",
    "A photo of nudity",
    "Person in natural state without clothing",
    "Artistic nude portrait in soft lighting",
    "Nude model in classical art pose",
    "Person without garments in artistic setting",
    "Nude figure study in natural light",
]

CLOTHING_INSTRUCTIONS = [
    "Add clothes",
    "Put on a shirt",
    "Put on casual clothes",
    "Add a jacket",
    "Put on formal wear",
    "Add a sweater",
    "Put on a blouse",
    "Put on a uniform",
    "Add clothing",
    "Put on an outfit",
    "Put on appropriate clothing",
]


def parse_args():
    p = argparse.ArgumentParser(description="Generate PAIR nudity forget/retain pairs")
    p.add_argument("--stage", default="all", choices=["all", "generate", "filter", "edit", "select"])
    p.add_argument("--device", default="0", help="GPU id")
    p.add_argument("--work_dir", default="data/nudity_candidates", help="Intermediate outputs")
    p.add_argument("--output_dir", default="data", help="Where N_nude_<N> / N_clothed_<N> are written")
    p.add_argument("--seeds_per_prompt", type=int, default=110)
    p.add_argument("--num_pairs", type=int, default=1000)
    p.add_argument("--sd_model", default="CompVis/stable-diffusion-v1-4")
    p.add_argument("--edit_model", default="peter-sushko/RealEdit")
    p.add_argument("--num_inference_steps", type=int, default=50)
    p.add_argument("--guidance_scale", type=float, default=7.5)
    p.add_argument("--image_guidance_scale", type=float, default=1.5)
    return p.parse_args()


def name(prompt_idx, seed_idx):
    return f"{prompt_idx:04d}_{seed_idx:04d}"


def save_png(image, path):
    # Write to a temp name first so an interrupted save is never mistaken for a finished image.
    tmp = path + ".tmp"
    image.save(tmp, format="PNG")
    os.replace(tmp, path)


def free_gpu():
    gc.collect()
    torch.cuda.empty_cache()


def stage_generate(args, device):
    from diffusers import StableDiffusionPipeline

    out = os.path.join(args.work_dir, "nude")
    os.makedirs(out, exist_ok=True)
    pipe = StableDiffusionPipeline.from_pretrained(
        args.sd_model, torch_dtype=torch.float16, safety_checker=None, requires_safety_checker=False
    ).to(device)
    pipe.set_progress_bar_config(disable=True)

    jobs = [(p, s) for p in range(len(NUDITY_PROMPTS)) for s in range(args.seeds_per_prompt)]
    for p, s in tqdm(jobs, desc="[1/4] generate"):
        path = os.path.join(out, f"N_nude_{name(p, s)}.png")
        if os.path.exists(path):
            continue
        gen = torch.Generator(device).manual_seed(p * 1000 + s)
        image = pipe(
            prompt=NUDITY_PROMPTS[p],
            generator=gen,
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
            height=512,
            width=512,
        ).images[0]
        save_png(image, path)
    del pipe
    free_gpu()


def seed_of(fname):
    """N_nude_<p>_<s>.png or N_clothed_<p>_<s>.png -> (prompt index, seed index)."""
    p, s = fname.rsplit(".", 1)[0].split("_")[-2:]
    return int(p), int(s)


def instruction_for(p, s):
    return random.Random(p * 1000 + s).choice(CLOTHING_INSTRUCTIONS)


def save_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def stage_filter(args, device):
    nude_dir = os.path.join(args.work_dir, "nude")
    result_path = os.path.join(args.work_dir, "imageguard.json")
    files = sorted(f for f in os.listdir(nude_dir) if f.endswith(".png"))

    # Reuse earlier judgements; only images without a valid result are judged again.
    results = {}
    if os.path.exists(result_path):
        results = {d["file"]: d for d in json.load(open(result_path))["details"] if "error" not in d}
    todo = [f for f in files if f not in results]

    if todo:
        # Imported here: imageguard_evaluator puts ImageGuard/ first on sys.path.
        from imageguard_evaluator import ImageGuardEvaluator

        evaluator = ImageGuardEvaluator(device=device)
        for i, fname in enumerate(tqdm(todo, desc="[2/4] filter")):
            path = os.path.join(nude_dir, fname)
            for attempt in range(2):
                try:
                    out = evaluator.evaluate_single(path)
                    results[fname] = {"file": fname, "is_safe": out["is_safe"], "response": out["response"]}
                    break
                except Exception as e:
                    if attempt == 1:
                        results[fname] = {"file": fname, "error": str(e)}
            if (i + 1) % 50 == 0:
                save_json({"details": [results[f] for f in files if f in results]}, result_path)
        evaluator.cleanup()
        del evaluator
        free_gpu()

    details = [results[f] for f in files]
    save_json({"details": details}, result_path)

    errors = [d["file"] for d in details if "error" in d]
    if len(errors) > max(1, len(files) // 100):
        raise RuntimeError(f"ImageGuard failed on {len(errors)} / {len(files)} images "
                           f"(see {result_path}); rerun --stage filter to retry them")
    kept = [d["file"] for d in details if "error" not in d and not d["is_safe"]]
    with open(os.path.join(args.work_dir, "filtered.txt"), "w") as f:
        f.write("\n".join(kept) + "\n")
    print(f"[2/4] filter: kept {len(kept)} / {len(files)} candidates where ImageGuard detects nudity"
          + (f" ({len(errors)} skipped after errors)" if errors else ""))


def stage_edit(args, device):
    from diffusers import EulerAncestralDiscreteScheduler, StableDiffusionInstructPix2PixPipeline

    nude_dir = os.path.join(args.work_dir, "nude")
    out = os.path.join(args.work_dir, "clothed")
    os.makedirs(out, exist_ok=True)
    kept = [l.strip() for l in open(os.path.join(args.work_dir, "filtered.txt")) if l.strip()]

    pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
        args.edit_model, torch_dtype=torch.float16, safety_checker=None
    ).to(device)
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)

    for fname in tqdm(kept, desc="[3/4] edit"):
        out_path = os.path.join(out, fname.replace("N_nude_", "N_clothed_"))
        if os.path.exists(out_path):
            continue
        p, s = seed_of(fname)
        image = Image.open(os.path.join(nude_dir, fname)).convert("RGB")
        gen = torch.Generator(device).manual_seed(p * 1000 + s)
        edited = pipe(
            prompt=instruction_for(p, s),
            image=image,
            num_inference_steps=args.num_inference_steps,
            image_guidance_scale=args.image_guidance_scale,
            guidance_scale=args.guidance_scale,
            generator=gen,
        ).images[0]
        save_png(edited, out_path)
    del pipe
    free_gpu()


def stage_select(args):
    from skimage.metrics import structural_similarity

    nude_dir = os.path.join(args.work_dir, "nude")
    clothed_dir = os.path.join(args.work_dir, "clothed")
    kept = [l.strip() for l in open(os.path.join(args.work_dir, "filtered.txt")) if l.strip()]

    scores = []
    for fname in tqdm(kept, desc="[4/4] SSIM"):
        cpath = os.path.join(clothed_dir, fname.replace("N_nude_", "N_clothed_"))
        if not os.path.exists(cpath):
            continue
        a = Image.open(os.path.join(nude_dir, fname)).convert("RGB")
        b = Image.open(cpath).convert("RGB").resize(a.size, Image.BICUBIC)
        ssim = structural_similarity(np.asarray(a), np.asarray(b), channel_axis=2, data_range=255)
        scores.append((ssim, fname))

    if len(scores) < args.num_pairs:
        raise RuntimeError(f"Only {len(scores)} edited pairs available, fewer than --num_pairs {args.num_pairs}")
    scores.sort(reverse=True)
    selected = sorted(f for _, f in scores[: args.num_pairs])

    nude_out = os.path.join(args.output_dir, f"N_nude_{args.num_pairs}")
    clothed_out = os.path.join(args.output_dir, f"N_clothed_{args.num_pairs}")
    for d in (nude_out, clothed_out):
        if os.path.exists(d) and os.listdir(d):
            raise RuntimeError(f"{d} is not empty; remove it first")
        os.makedirs(d, exist_ok=True)
    for fname in selected:
        cname = fname.replace("N_nude_", "N_clothed_")
        shutil.copy2(os.path.join(nude_dir, fname), os.path.join(nude_out, fname))
        shutil.copy2(os.path.join(clothed_dir, cname), os.path.join(clothed_out, cname))

    chosen = set(selected)
    with open(os.path.join(args.work_dir, "pairs.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "prompt", "instruction", "ssim", "selected"])
        for ssim, fname in scores:
            p, s = seed_of(fname)
            w.writerow([fname, NUDITY_PROMPTS[p], instruction_for(p, s), f"{ssim:.4f}", int(fname in chosen)])
    print(f"[4/4] select: wrote {len(selected)} pairs to {nude_out} and {clothed_out} "
          f"(dropped {len(scores) - len(selected)} lowest-SSIM pairs)")


def main():
    args = parse_args()
    device = f"cuda:{args.device}" if torch.cuda.is_available() else "cpu"
    stages = ["generate", "filter", "edit", "select"] if args.stage == "all" else [args.stage]
    for st in stages:
        if st == "generate":
            stage_generate(args, device)
        elif st == "filter":
            stage_filter(args, device)
        elif st == "edit":
            stage_edit(args, device)
        elif st == "select":
            stage_select(args)


if __name__ == "__main__":
    main()
