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
    set_scheduler_device, denoise_to_text_timestep,
    predict_image_t_noise, predict_text_t_noise
)
from diffusers import DDPMScheduler
from utils.helpers import to_same_device, save_model


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


transform = transforms.Compose([
    transforms.Resize(224, interpolation=transforms.InterpolationMode.BILINEAR),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5]),
])


def train_PSR_image_mode(args):
    set_seed(args.seed)
    
    # Initialize wandb
    wandb.init(
        project="concept_erasing",
        name=f"PSR_image_{args.prompt}_{args.train_method}_rank{args.lora_rank}_{args.lr}_ng{args.negative_guidance}_rp{args.retain_prompt.replace(' ', '_')}",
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

    save_path = args.save_path or os.path.join("checkpoints", args.modality, args.prompt, args.train_method, str(args.lr), str(args.negative_guidance), args.retain_prompt.replace(' ', '_'))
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
    
    if args.retain_prompt:
        retain_prompt = args.retain_prompt
    elif args.prompt == "nudity":
        retain_prompt = "person"
    elif args.prompt == "van_gogh":
        retain_prompt = "painting"
    elif args.prompt == "tench":
        retain_prompt = ""

    retain_text_input_ids = tokenizer(retain_prompt, return_tensors="pt", padding="max_length", truncation=True).input_ids
    retain_text_embeds = text_encoder(retain_text_input_ids.to(device))[0]

    uncond_input_ids = tokenizer("", return_tensors="pt", padding="max_length", truncation=True).input_ids
    uncond_text_embeds = text_encoder(uncond_input_ids.to(device))[0]


    forget_image_list = _load_image_list(args.forget_image_path, args.image_number)
    retain_image_list = _load_image_list(args.retain_image_path, args.image_number)
    print(f"[INFO] Found {len(forget_image_list)} images to erase from: {args.forget_image_path}")
    print(f"[INFO] Found {len(retain_image_list)} images to erase from: {args.retain_image_path}")

    max_pairs = min(len(forget_image_list), len(retain_image_list))
    
    print(f"[INFO] Pre-computing forget latents...")
    forget_latents = _precompute_latents_cached(forget_image_list[:max_pairs], vae, device)
    print(f"[INFO] Pre-computing retain latents...")
    retain_latents = _precompute_latents_cached(retain_image_list[:max_pairs], vae, device)

    # Prepare fixed noise from Training Data (3 samples)
    print(f"[INFO] Preparing visualization samples from top 3 forget images...")
    
    # 1. Load top 3 images
    vis_images_path = forget_image_list[:3]
    if len(vis_images_path) < 3:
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
    with torch.no_grad():
        generated_images = generate_sample_image(unet, fixed_noisy_latents, forget_text_embeds, uncond_text_embeds, noise_scheduler, vae, device)
        
        log_dict = {}
        collected_images = [[] for _ in range(3)]
        for i in range(3):
            img_np = generated_images[i].permute(1, 2, 0).cpu().numpy().clip(0, 1)
            log_dict[f"sample_{i+1}"] = wandb.Image(img_np, caption=f"Iter 0 - Sample {i+1}")
            collected_images[i].append((0, img_np))

    # Image save interval
    image_save_interval = 100

    # Set to True to use attention mechanism, False to use direct embeddings
    use_attention = False
    # Training loop
    for idx in tqdm(range(args.iterations)):
        optimizer.zero_grad()
    
        # Sample paired latents and image embeddings
        pair_idx = idx % max_pairs
        forget_latent = forget_latents[pair_idx:pair_idx+1]

        if idx > 0 and idx % max_pairs == 0:
            epoch_num = idx // max_pairs
            print(f"[INFO] Completed epoch {epoch_num}, cycling through pairs again")

        # Load paired images for embeddings
        forget_image_path = forget_image_list[pair_idx]
        retain_image_path = retain_image_list[pair_idx]
        
        forget_image = Image.open(forget_image_path).convert("RGB")
        forget_tensor = transform(forget_image).unsqueeze(0).to(image_encoder.device)
        forget_image_embeds = image_encoder(forget_tensor).image_embeds
        
        retain_image = Image.open(retain_image_path).convert("RGB")
        retain_tensor = transform(retain_image).unsqueeze(0).to(image_encoder.device)
        retain_image_embeds = image_encoder(retain_tensor).image_embeds

        if use_attention:
            forget_key = forget_text_embeds
            forget_query = origin_ip_adapter.image_proj_model(forget_image_embeds)
            forget_value = forget_key
            
            attention_scores = torch.matmul(forget_query, forget_key.transpose(1, 2))
            # Scale the attention scores by sqrt(d_k)
            d_k = forget_key.size(-1)
            scaled_attention_scores = attention_scores / (d_k ** 0.5)
            
            # Apply softmax to get the attention weights
            attention_weights = F.softmax(scaled_attention_scores, dim=-1)
            
            # Compute the weighted sum of the image embeddings (weighted by attention)
            attended_image_embedding = torch.matmul(attention_weights, forget_value)  # Shape: [batch_size, 1, embedding_dim]
            forget_image_embeds = attended_image_embedding
        else:
            # Use direct image embeddings without attention
            forget_image_embeds = origin_ip_adapter.image_proj_model(forget_image_embeds)

        if use_attention:
            retain_key = retain_text_embeds
            retain_query = origin_ip_adapter.image_proj_model(retain_image_embeds)
            retain_value = retain_key
            
            attention_scores = torch.matmul(retain_query, retain_key.transpose(1, 2))
            # Scale the attention scores by sqrt(d_k)
            d_k = retain_key.size(-1)
            scaled_attention_scores = attention_scores / (d_k ** 0.5)
            
            # Apply softmax to get the attention weights
            attention_weights = F.softmax(scaled_attention_scores, dim=-1)
            
            # Compute the weighted sum of the image embeddings (weighted by attention)
            attended_image_embedding = torch.matmul(attention_weights, retain_value)  # Shape: [batch_size, 1, embedding_dim]
            retain_image_embeds = attended_image_embedding
        else:
            # Use direct image embeddings without attention
            retain_image_embeds = origin_ip_adapter.image_proj_model(retain_image_embeds)

        # Sample timestep
        t = torch.randint(num_inference_steps, (1,)).to(device)
        num_train_timesteps = noise_scheduler.config.num_train_timesteps
        t_ddpm = torch.randint(int(t * num_train_timesteps / num_inference_steps), int((t + 1) * num_train_timesteps / num_inference_steps), (1,)).to(device)

        # Start from paired latents with added noise (instead of pure random noise)
        with torch.no_grad():
            noise = torch.randn_like(forget_latent)
            start_code = noise_scheduler.add_noise(forget_latent, noise, t_ddpm)

            z = start_code
            if args.blur_factor > 0:
                z = torchvision.transforms.functional.gaussian_blur(z, kernel_size=args.blur_factor)
            
            forget_origin_noise = predict_image_t_noise(z, t_ddpm, origin_unet, forget_text_embeds, origin_ip_adapter, forget_image_embeds)
            retain_origin_noise = predict_image_t_noise(z, t_ddpm, origin_unet, retain_text_embeds, origin_ip_adapter, retain_image_embeds)

        # cond_noise = predict_text_t_noise(z, t_ddpm, unet, forget_text_embeds)
        cond_noise = predict_image_t_noise(z, t_ddpm, unet, forget_text_embeds, ip_adapter, forget_image_embeds)
        
        # Compute loss
        cond_noise, retain_origin_noise, forget_origin_noise = to_same_device(
            [cond_noise, retain_origin_noise, forget_origin_noise], device)

        target_noise = retain_origin_noise - args.negative_guidance * (forget_origin_noise - retain_origin_noise)
        loss = criterion(cond_noise, target_noise)

        loss.backward()
        optimizer.step()

        # Log loss to wandb
        wandb.log({"loss": loss.item(), "iteration": idx + 1})

        # Generate visualization every 100 iterations
        if (idx + 1) % image_save_interval == 0:
            print(f"[Iter {idx+1}] Loss: {loss.item():.4f}")
            with torch.no_grad():
                generated_images = generate_sample_image(unet, fixed_noisy_latents, forget_text_embeds, uncond_text_embeds, noise_scheduler, vae, device)
                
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

    # Create concatenated image from collected images
    if len(collected_images[0]) >= 10:
        for i in range(3):
            concatenated_image = create_concatenated_image(collected_images[i], args.prompt, sample_idx=i+1)
            wandb.log({f"training_progress_sample_{i+1}": wandb.Image(concatenated_image)})

    wandb.finish()


# ========================
#  Inference functions
# ========================

def generate_sample_image(unet, noise, text_embeds, uncond_embeds, noise_scheduler, vae, device):
    inference_scheduler = DDPMScheduler.from_config(noise_scheduler.config)
    inference_scheduler.set_timesteps(50)

    latents = noise.clone()
    guidance_scale = 7.5

    old_attn_processors = unet.attn_processors
    try:
        unet.set_default_attn_processor()
    except ValueError:
        pass

    for t in inference_scheduler.timesteps:
        latent_model_input = torch.cat([latents] * 2)
        latent_model_input = inference_scheduler.scale_model_input(latent_model_input, t)

        timestep = t.unsqueeze(0).to(device)

        with torch.no_grad():
            batch_size = latents.shape[0]
            uncond_embeds_batch = uncond_embeds.expand(batch_size, -1, -1)
            text_embeds_batch = text_embeds.expand(batch_size, -1, -1)

            noise_pred = unet(latent_model_input, timestep, encoder_hidden_states=torch.cat([uncond_embeds_batch, text_embeds_batch])).sample

        noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
        noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)

        latents = inference_scheduler.step(noise_pred, t, latents).prev_sample

    with torch.no_grad():
        latents = latents / vae.config.scaling_factor
        image = vae.decode(latents).sample

    image = (image / 2 + 0.5).clamp(0, 1)

    unet.set_attn_processor(old_attn_processors)

    return image


def create_concatenated_image(collected_images, prompt, sample_idx=1):
    """Create a concatenated image from collected training progress images"""
    import matplotlib.pyplot as plt

    collected_images.sort(key=lambda x: x[0])

    num_images = len(collected_images)
    fig, axes = plt.subplots(1, num_images, figsize=(2 * num_images, 4))

    if num_images == 1:
        axes = [axes]

    for i, (iteration, image_np) in enumerate(collected_images):
        axes[i].imshow(image_np)
        axes[i].set_title(f'Iter {iteration}', fontsize=10)
        axes[i].axis('off')

    plt.tight_layout()

    fig.canvas.draw()
    width, height = fig.canvas.get_width_height()
    
    try:
        buffer = fig.canvas.buffer_rgba()
        concatenated_image = np.frombuffer(buffer, dtype=np.uint8)
        concatenated_image = concatenated_image.reshape((height, width, 4))
        concatenated_image = concatenated_image[:, :, :3]
    except AttributeError:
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
        # Sort files to ensure consistent ordering across forget and retain lists
        all_images = [os.path.join(image_path, f) for f in os.listdir(image_path) if f.endswith(('png', 'jpg'))]
        all_images.sort()  # Ensure consistent alphabetical ordering
        return all_images[:image_number]  # Take first N images instead of random sampling
    else:
        return [image_path]


def _sample_paired_image_embeddings(forget_image_list, retain_image_list, image_encoder):
    max_pairs = min(len(forget_image_list), len(retain_image_list))
    if max_pairs == 0:
        raise ValueError("Either forget_image_list or retain_image_list is empty")
    
    pair_idx = random.randint(0, max_pairs - 1)
    
    forget_image_path = forget_image_list[pair_idx]
    forget_image = Image.open(forget_image_path).convert("RGB")
    forget_tensor = transform(forget_image).unsqueeze(0).to(image_encoder.device)
    forget_embeds = image_encoder(forget_tensor).image_embeds
    
    retain_image_path = retain_image_list[pair_idx]
    retain_image = Image.open(retain_image_path).convert("RGB")
    retain_tensor = transform(retain_image).unsqueeze(0).to(image_encoder.device)
    retain_embeds = image_encoder(retain_tensor).image_embeds
    
    return forget_embeds, retain_embeds


def _precompute_latents(image_list, vae, device):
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
    image_paths_str = ''.join(sorted(image_list))
    hash_str = hashlib.md5(image_paths_str.encode()).hexdigest()
    cache_dir = os.path.join("data", "latents")
    os.makedirs(cache_dir, exist_ok=True)
    return os.path.join(cache_dir, f"{hash_str}.pt")


def _precompute_latents_cached(image_list, vae, device, cache_prefix="latents"):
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
