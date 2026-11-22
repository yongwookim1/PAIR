import os
import random
import yaml
import hashlib
from tqdm import tqdm
from PIL import Image
import wandb
import numpy as np

import torch
import torch.nn.functional as F
import torchvision
from torchvision import transforms
from transformers import CLIPVisionModelWithProjection

from utils.training_utils import get_training_params
from utils.model_utils import (
    load_unet, load_others,
    ImageProjModel, IPAdapter, get_attn_processor,
    add_lora_to_unet,
    merge_lora_to_unet
)
from utils.diffusion_utils import (
    set_scheduler_device, predict_text_t_noise, predict_image_t_noise
)
from diffusers import DDPMScheduler
from utils.helpers import to_same_device, save_model


clip_transform = transforms.Compose([
    transforms.Resize(224, interpolation=transforms.InterpolationMode.BILINEAR),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5]),
])


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def train_PSR_drop_mode(args):
    set_seed(args.seed)
    # Initialize wandb
    dropout_prob = args.condition_dropout_prob
    wandb.init(
        project="concept_erasing",
        name=f"PSR_drop_{args.prompt}_{args.train_method}_rank{args.lora_rank}_{args.lr}_ng{args.negative_guidance}_dp{dropout_prob}",
        config=vars(args),
        mode="online"
    )

    device_list = [f'cuda:{int(d.strip())}' for d in args.devices.split(',')]
    device = torch.device(device_list[0])

    origin_unet = load_unet(args.ckpt_path, requires_grad=False).to(device)
    unet = load_unet(args.ckpt_path, requires_grad=True).to(device)

    if args.unet_ckpt_path:
        checkpoint = torch.load(args.unet_ckpt_path, map_location='cpu')
        unet.load_state_dict(checkpoint, strict=False)
        print(f"[Loading] Loaded UNet checkpoint from {args.unet_ckpt_path}")

    unet.train()
    origin_unet.eval()

    vae, tokenizer, text_encoder, noise_scheduler, _ = load_others(args.ckpt_path, requires_grad=False)
    text_encoder = text_encoder.to(device)
    vae = vae.to(device)

    # Load image encoder first
    image_encoder = CLIPVisionModelWithProjection.from_pretrained(args.image_encoder_path).to(device)
    image_encoder.requires_grad_(False)

    # Initialize IP-Adapter BEFORE LoRA to avoid conflicts
    print("[INFO] Initializing IP-Adapter before LoRA...")
    
    # Set attention processors for both unets
    attn_procs = get_attn_processor(unet)
    unet.set_attn_processor(attn_procs)

    origin_attn_procs = get_attn_processor(origin_unet)
    origin_unet.set_attn_processor(origin_attn_procs)

    # Create image projection models
    image_proj_model = ImageProjModel(
        cross_attention_dim=unet.config.cross_attention_dim,
        clip_embeddings_dim=image_encoder.config.projection_dim,
        clip_extra_context_tokens=4,
    )

    origin_image_proj_model = ImageProjModel(
        cross_attention_dim=origin_unet.config.cross_attention_dim,
        clip_embeddings_dim=image_encoder.config.projection_dim,
        clip_extra_context_tokens=4,
    )

    adapter_modules = torch.nn.ModuleList(unet.attn_processors.values())
    origin_adapter_modules = torch.nn.ModuleList(origin_unet.attn_processors.values())
    
    ip_adapter_path = args.ip_adapter
    ip_adapter = IPAdapter(unet, image_proj_model, adapter_modules, ip_adapter_path).to(device)
    origin_ip_adapter = IPAdapter(origin_unet, origin_image_proj_model, origin_adapter_modules, ip_adapter_path).to(device)
    
    print("[INFO] IP-Adapter initialized successfully")

    # Initialize LoRA AFTER IP-Adapter setup
    if args.lora_init_method is not None:
        print(f"[INFO] Initializing LoRA with method: {args.lora_init_method}...")
        lora_modules = add_lora_to_unet(
            unet,
            tokenizer=tokenizer,
            text_encoder=text_encoder,
            vae=vae,
            scheduler=noise_scheduler,
            device=device,
            train_method=args.train_method,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_init_method=args.lora_init_method,
            lora_init_prompt=args.lora_init_prompt,
            forget_image_path=args.forget_image_path,
            retain_image_path=args.retain_image_path,
            fisher_loss=args.fisher_loss,
        )
        if args.lora_ckpt_path:
            lora_modules.load_state_dict(torch.load(args.lora_ckpt_path))
            unet.load_state_dict(torch.load(args.remained_unet_ckpt_path))
            print(f"[Loading] Loaded LoRA checkpoint from {args.lora_ckpt_path}")
            print(f"[Loading] Loaded remained UNet checkpoint from {args.remained_unet_ckpt_path}")
        parameters = lora_modules.parameters()
        print("[INFO] LoRA initialized successfully")
    else:
        parameters = get_training_params(unet, args.train_method)

    optimizer = torch.optim.Adam(parameters, lr=args.lr)
    criterion = torch.nn.MSELoss()
    num_inference_steps = args.num_inference_steps

    noise_scheduler.set_timesteps(num_inference_steps)
    set_scheduler_device(noise_scheduler, device)

    save_path = args.save_path or os.path.join("checkpoints", args.modality, args.prompt, args.train_method, str(args.lr), str(args.negative_guidance), str(args.condition_dropout_prob), str(args.use_text_guide), args.retain_prompt.replace(' ', '_'))
    if args.lora_init_method == None:
        unet_save_path = os.path.join(save_path, "unet")
        os.makedirs(unet_save_path, exist_ok=True)
    elif args.lora_init_method == 'default':
        lora_save_path = os.path.join(save_path, str(args.lora_rank), "default")
        os.makedirs(lora_save_path, exist_ok=True)
    elif args.lora_init_method == 'dora':
        lora_save_path = os.path.join(save_path, str(args.lora_rank), "dora")
        os.makedirs(lora_save_path, exist_ok=True)
    elif args.lora_init_method == 'fisher':
        lora_save_path = os.path.join(save_path, str(args.lora_rank), "fisher", args.forget_image_path.split('/')[-1])
        os.makedirs(lora_save_path, exist_ok=True)
    elif args.lora_init_method == 'fidora':
        lora_save_path = os.path.join(save_path, str(args.lora_rank), "fidora", args.forget_image_path.split('/')[-1])
        os.makedirs(lora_save_path, exist_ok=True)

    # Prepare text embeddings
    forget_text_input_ids = tokenizer(args.prompt, return_tensors="pt", padding="max_length", truncation=True).input_ids
    forget_text_embeds = text_encoder(forget_text_input_ids.to(device))[0]

    if args.retain_prompt is not None:
        retain_prompt = args.retain_prompt
    else:
        if args.prompt == "nudity":
            retain_prompt = "a person wearing clothes"
        elif args.prompt == "VanGogh":
            retain_prompt = "painting"
        elif args.prompt == "tench":
            retain_prompt = ""
        else:
            retain_prompt = ""

    retain_text_input_ids = tokenizer(retain_prompt, return_tensors="pt", padding="max_length", truncation=True).input_ids
    retain_text_embeds = text_encoder(retain_text_input_ids.to(device))[0]

    uncond_input_ids = tokenizer("", return_tensors="pt", padding="max_length", truncation=True).input_ids
    uncond_text_embeds = text_encoder(uncond_input_ids.to(device))[0]

    # Pre-compute forget prompt embeddings for cycling
    if args.prompt == "nudity":
        forget_prompts = ["naked", "nudity", "nude"]
    elif args.prompt == "van_gogh":
        forget_prompts = ["Van Gogh", "A painting of Van Gogh", "Vincent Van Gogh"]
    elif args.prompt == "VanGogh":
        forget_prompts = ["Van Gogh"]
    elif args.prompt == "tench":
        forget_prompts = ["tench"]
    elif args.prompt == "church":
        forget_prompts = ["church"]
    else:
        forget_prompts = [args.prompt]
    print(f"[INFO] Forget prompts: {forget_prompts}")
    
    forget_prompt_embeds = []
    for prompt in forget_prompts:
        input_ids = tokenizer(prompt, return_tensors="pt", padding="max_length", truncation=True).input_ids
        embeds = text_encoder(input_ids.to(device))[0]
        forget_prompt_embeds.append(embeds)

    # Load image pairs and pre-compute latents
    forget_image_list = _load_image_list(args.forget_image_path, args.image_number)
    retain_image_list = _load_image_list(args.retain_image_path, args.image_number)
    print(f"[INFO] Found {len(forget_image_list)} forget images from: {args.forget_image_path}")
    print(f"[INFO] Found {len(retain_image_list)} retain images from: {args.retain_image_path}")

    max_pairs = min(len(forget_image_list), len(retain_image_list))
    
    print(f"[INFO] Pre-computing forget latents...")
    forget_latents = _precompute_latents_cached(forget_image_list[:max_pairs], vae, device)
    print(f"[INFO] Pre-computing retain latents...")
    retain_latents = _precompute_latents_cached(retain_image_list[:max_pairs], vae, device)

    # ==================================================
    # Prepare fixed noise from Training Data (3 samples)
    # ==================================================
    print(f"[INFO] Preparing visualization samples from top 3 forget images...")
    
    # 1. Load top 3 images
    vis_images_path = forget_image_list[:3]
    if len(vis_images_path) < 3:
        # If fewer than 3, duplicate
        vis_images_path = vis_images_path * 3
        vis_images_path = vis_images_path[:3]
    
    # 2. Transform and Encode
    vae_transform = transforms.Compose([
        transforms.Resize(512, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.CenterCrop(512),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])
    
    vis_latents_list = []
    for path in vis_images_path:
        img = Image.open(path).convert("RGB")
        tensor = vae_transform(img).unsqueeze(0).to(device)
        with torch.no_grad():
            latent = vae.encode(tensor).latent_dist.sample() * vae.config.scaling_factor
        vis_latents_list.append(latent)
    
    # Stack to shape (3, 4, 64, 64)
    vis_clean_latents = torch.cat(vis_latents_list, dim=0)
    
    # 3. Add Maximum Noise (approximating pure noise but seeded by image structure)
    torch.manual_seed(42)
    vis_noise = torch.randn_like(vis_clean_latents)
    # Timestep T (max step)
    timesteps = torch.tensor([noise_scheduler.config.num_train_timesteps - 1] * 3, device=device).long()
    
    # Start Code: Image + Max Noise
    fixed_noisy_latents = noise_scheduler.add_noise(vis_clean_latents, vis_noise, timesteps)
    
    # Visualization before training
    print(f"[INFO] Generating sample images before training...")
    with torch.no_grad():
        # Generate 3 images at once
        generated_images = generate_sample_image(unet, fixed_noisy_latents, forget_text_embeds, uncond_text_embeds, noise_scheduler, vae, device)
        
        # Log to WandB and collect images
        log_dict = {}
        collected_images = [[] for _ in range(3)]
        for i in range(3):
            img_np = generated_images[i].permute(1, 2, 0).cpu().numpy().clip(0, 1)
            log_dict[f"sample_{i+1}"] = wandb.Image(img_np, caption=f"Iter 0 - Sample {i+1}")
            collected_images[i].append((0, img_np))

    # Image save interval: every 100 iterations
    image_save_interval = 100

    # Training loop
    for idx in tqdm(range(args.iterations)):
        # Cycle through pre-computed forget prompt embeddings
        current_forget_embeds = forget_prompt_embeds[idx % len(forget_prompts)]

        optimizer.zero_grad()

        # Sample paired latents from pre-computed latents
        pair_idx = idx % max_pairs
        forget_latent = forget_latents[pair_idx:pair_idx+1]

        if idx > 0 and idx % max_pairs == 0:
            epoch_num = idx // max_pairs
            print(f"[INFO] Completed epoch {epoch_num}, cycling through pairs again")

        # Load paired images for embeddings
        forget_image_path = forget_image_list[pair_idx]
        retain_image_path = retain_image_list[pair_idx]
        
        forget_image = Image.open(forget_image_path).convert("RGB")
        forget_tensor = clip_transform(forget_image).unsqueeze(0).to(image_encoder.device)
        forget_image_embeds = image_encoder(forget_tensor).image_embeds
        
        retain_image = Image.open(retain_image_path).convert("RGB")
        retain_tensor = clip_transform(retain_image).unsqueeze(0).to(image_encoder.device)
        retain_image_embeds = image_encoder(retain_tensor).image_embeds

        # Save original embeddings before text-guide modification
        forget_image_embeds_orig = forget_image_embeds
        retain_image_embeds_orig = retain_image_embeds

        # Apply text-guided attention if enabled
        use_text_guide = args.use_text_guide
        if use_text_guide:
            # Project images first
            forget_image_proj = origin_ip_adapter.image_proj_model(forget_image_embeds)
            retain_image_proj = origin_ip_adapter.image_proj_model(retain_image_embeds)

            # Forget image attention: image attends to text
            forget_query = forget_image_proj
            forget_key = current_forget_embeds
            forget_value = forget_key

            forget_attention_scores = torch.matmul(forget_query, forget_key.transpose(1, 2))
            d_k = forget_key.size(-1)
            forget_scaled_scores = forget_attention_scores / torch.sqrt(torch.tensor(d_k, dtype=torch.float32, device=device))
            forget_attention_weights = F.softmax(forget_scaled_scores, dim=-1)
            forget_image_embeds = torch.matmul(forget_attention_weights, forget_value)

            # Retain image attention: retain image attends to text
            retain_query = retain_image_proj
            retain_key = current_forget_embeds
            retain_value = retain_key

            retain_attention_scores = torch.matmul(retain_query, retain_key.transpose(1, 2))
            retain_scaled_scores = retain_attention_scores / torch.sqrt(torch.tensor(d_k, dtype=torch.float32, device=device))
            retain_attention_weights = F.softmax(retain_scaled_scores, dim=-1)
            retain_image_embeds = torch.matmul(retain_attention_weights, retain_value)

        # Dropout: randomly drop image conditioning
        is_dropped = random.random() < dropout_prob

        # Sample timestep
        t = torch.randint(num_inference_steps, (1,)).to(device)
        num_train_timesteps = noise_scheduler.config.num_train_timesteps
        t_ddpm = torch.randint(int(t * num_train_timesteps / num_inference_steps), int((t + 1) * num_train_timesteps / num_inference_steps), (1,)).to(device)

        # Start from paired latents with added noise
        with torch.no_grad():
            noise = torch.randn_like(forget_latent)
            start_code = noise_scheduler.add_noise(forget_latent, noise, t_ddpm)
            z = start_code

            # When dropped, use text-only conditioning (pass dummy image embeds but flag as dropped)
            # When not dropped, use actual image embeddings
            forget_image_embeds_input = forget_image_embeds
            retain_image_embeds_input = retain_image_embeds
            
        # Pass is_dropped flag to properly handle text-only vs image+text conditioning
        forget_origin_noise = predict_image_t_noise(z, t_ddpm, origin_unet, current_forget_embeds, origin_ip_adapter, forget_image_embeds_input, is_dropped=is_dropped)
        retain_origin_noise = predict_image_t_noise(z, t_ddpm, origin_unet, retain_text_embeds, origin_ip_adapter, retain_image_embeds_input, is_dropped=is_dropped)

        # Predict noise using trained model with dropout flag
        cond_noise = predict_image_t_noise(z, t_ddpm, unet, current_forget_embeds, ip_adapter, forget_image_embeds, is_dropped=is_dropped)

        # Compute loss
        cond_noise, retain_origin_noise, forget_origin_noise = to_same_device(
            [cond_noise, retain_origin_noise, forget_origin_noise], device)

        target_noise = retain_origin_noise - args.negative_guidance * (forget_origin_noise - retain_origin_noise)
        loss = criterion(cond_noise, target_noise)

        loss.backward()
        optimizer.step()

        # Log loss to wandb
        condition_type = "text" if is_dropped else "image"
        wandb.log({"loss": loss.item(), "iteration": idx + 1, "condition_type": condition_type})

        # Generate visualization every 100 iterations
        if (idx + 1) % image_save_interval == 0:
            print(f"[Iter {idx+1}] Loss: {loss.item():.4f}")
            with torch.no_grad():
                # Use the same prompt embedding as training (last iteration's prompt)
                generated_images = generate_sample_image(unet, fixed_noisy_latents, current_forget_embeds, uncond_text_embeds, noise_scheduler, vae, device)
                
                # Log to WandB and collect images
                log_dict = {}
                for i in range(3):
                    img_np = generated_images[i].permute(1, 2, 0).cpu().numpy().clip(0, 1)
                    log_dict[f"sample_{i+1}"] = wandb.Image(img_np, caption=f"Iter {idx+1} - Sample {i+1}")
                    collected_images[i].append((idx + 1, img_np))
                wandb.log(log_dict)

        if (idx + 1) % args.save_iter == 0:
            if args.lora_init_method is not None:
                merged_unet = merge_lora_to_unet(unet, lora_modules)
                save_model(merged_unet, lora_save_path, idx+1, model_name='merged_unet')
                print(f"[Checkpoint] Saved model at iteration {idx + 1}")
            else:
                save_model(unet, unet_save_path, idx+1, model_name='unet')
                print(f"[Checkpoint] Saved model at iteration {idx + 1}")

    # Create concatenated image from collected images (100, 200, ..., 2000 iterations)
    # Check if we have collected images for the first sample (assuming all samples are collected if the first is)
    if len(collected_images[0]) >= 10:  
        
        # Create and log concatenated images for each sample
        for i in range(3):
            concatenated_image = create_concatenated_image(collected_images[i], args.prompt, sample_idx=i+1)
            wandb.log({f"training_progress_sample_{i+1}": wandb.Image(concatenated_image)})

    wandb.finish()


# ========================
#  Inference functions
# ========================

def generate_sample_image(unet, noise, text_embeds, uncond_embeds, noise_scheduler, vae, device):
    """Generate a sample image for visualization using the current model state"""
    # Set up inference scheduler
    inference_scheduler = DDPMScheduler.from_config(noise_scheduler.config)
    inference_scheduler.set_timesteps(50)  # Use 50 inference steps

    # Start from noise
    latents = noise.clone()

    # CFG guidance scale
    guidance_scale = 7.5

    # Save current attention processors and switch to default (avoid IP-Adapter during inference)
    old_attn_processors = unet.attn_processors
    
    # Check if IP-Adapter attention processors are set by checking the type
    has_ip_adapter = any(
        hasattr(proc, 'to_k_ip') for proc in unet.attn_processors.values()
    )
    
    if has_ip_adapter:
        # Switch to default attention processors for inference
        try:
            unet.set_default_attn_processor()
        except (ValueError, AttributeError) as e:
            print(f"[WARNING] Could not set default attention processor: {e}")
            # If we can't set default, we'll proceed with current processors
    
    for t in inference_scheduler.timesteps:
        # Expand latents for classifier-free guidance
        latent_model_input = torch.cat([latents] * 2)
        latent_model_input = inference_scheduler.scale_model_input(latent_model_input, t)

        timestep = t.unsqueeze(0).to(device)

        # Predict noise
        with torch.no_grad():
            # Expand text embeddings to match batch size (3)
            batch_size = latents.shape[0]
            uncond_embeds_batch = uncond_embeds.expand(batch_size, -1, -1)
            text_embeds_batch = text_embeds.expand(batch_size, -1, -1)

            noise_pred = unet(latent_model_input, timestep, encoder_hidden_states=torch.cat([uncond_embeds_batch, text_embeds_batch])).sample

        # Perform guidance
        noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
        noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)

        # Update latents
        latents = inference_scheduler.step(noise_pred, t, latents).prev_sample

    # Decode latents to image
    with torch.no_grad():
        latents = latents / vae.config.scaling_factor
        image = vae.decode(latents).sample

    # Convert to RGB and normalize
    image = (image / 2 + 0.5).clamp(0, 1)

    # Restore original attention processors if they were changed
    if has_ip_adapter:
        try:
            unet.set_attn_processor(old_attn_processors)
        except (ValueError, AttributeError) as e:
            print(f"[WARNING] Could not restore attention processors: {e}")

    return image


def create_concatenated_image(collected_images, prompt, sample_idx=1):
    """Create a concatenated image from collected training progress images"""
    import matplotlib.pyplot as plt

    # Sort images by iteration number
    collected_images.sort(key=lambda x: x[0])

    # Create figure with subplots
    # Adjust figsize based on number of images if needed, but 10 is expected max for now
    num_images = len(collected_images)
    fig, axes = plt.subplots(1, num_images, figsize=(2 * num_images, 4))

    # Handle case where there is only 1 image (returns axes object, not array)
    if num_images == 1:
        axes = [axes]

    for i, (iteration, image_np) in enumerate(collected_images):
        axes[i].imshow(image_np)
        axes[i].set_title(f'Iter {iteration}', fontsize=10)
        axes[i].axis('off')

    plt.tight_layout()

    # Convert to numpy array for wandb
    fig.canvas.draw()
    width, height = fig.canvas.get_width_height()
    
    try:
        # Use buffer_rgba which is compatible with modern Matplotlib
        buffer = fig.canvas.buffer_rgba()
        concatenated_image = np.frombuffer(buffer, dtype=np.uint8)
        concatenated_image = concatenated_image.reshape((height, width, 4))
        concatenated_image = concatenated_image[:, :, :3] # RGBA to RGB
    except AttributeError:
        # Fallback for older Matplotlib
        buffer = fig.canvas.tostring_rgb()
        concatenated_image = np.frombuffer(buffer, dtype=np.uint8)
        concatenated_image = concatenated_image.reshape((height, width, 3))

    concatenated_image = concatenated_image.astype(np.float32) / 255.0

    plt.close(fig)
    return concatenated_image


# ========================
#  Support functions
# ========================

def _load_image_list(image_path, image_number):
    if os.path.isdir(image_path):
        all_images = [os.path.join(image_path, f) for f in os.listdir(image_path) if f.endswith(('png', 'jpg'))]
        all_images.sort()
        return all_images[:image_number]
    else:
        return [image_path]


def _precompute_latents(image_list, vae, device):
    """Pre-compute all latents from image list before training"""
    vae_transform = transforms.Compose([
        transforms.Resize(512, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.CenterCrop(512),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])
    
    latents_list = []
    with torch.no_grad():
        for image_path in tqdm(image_list, desc="Pre-computing latents"):
            image = Image.open(image_path).convert("RGB")
            tensor = vae_transform(image).unsqueeze(0).to(device)
            latent = vae.encode(tensor).latent_dist.sample() * vae.config.scaling_factor
            latents_list.append(latent)
    
    return torch.cat(latents_list, dim=0)


def _get_cache_path(image_list, cache_prefix):
    """Generate cache file path based on image list hash"""
    image_paths_str = ''.join(sorted(image_list))
    hash_str = hashlib.md5(image_paths_str.encode()).hexdigest()
    cache_dir = os.path.join("data", "latents")
    os.makedirs(cache_dir, exist_ok=True)
    return os.path.join(cache_dir, f"{hash_str}.pt")


def _precompute_latents_cached(image_list, vae, device, cache_prefix="latents"):
    """Pre-compute latents with caching support"""
    cache_path = _get_cache_path(image_list, cache_prefix)
    
    if os.path.exists(cache_path):
        print(f"[Cache] Loading cached latents from {cache_path}")
        latents = torch.load(cache_path, map_location=device)
        return latents
    
    print(f"[Cache] Computing latents (cache miss)")
    latents = _precompute_latents(image_list, vae, device)
    
    torch.save(latents, cache_path)
    print(f"[Cache] Saved latents to {cache_path}")
    
    return latents

