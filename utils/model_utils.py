import torch
from diffusers.models.autoencoders import AutoencoderKL
from diffusers.models.unets import UNet2DConditionModel
from transformers import CLIPTextModel, CLIPTokenizer, CLIPVisionModelWithProjection
from diffusers.schedulers import DDPMScheduler, PNDMScheduler
from ip_adapter.utils import is_torch2_available
import numpy as np
from tqdm.auto import tqdm
import copy
import os
import glob
from PIL import Image
from torchvision import transforms

if is_torch2_available():
    from ip_adapter.attention_processor import IPAttnProcessor2_0 as IPAttnProcessor, AttnProcessor2_0 as AttnProcessor
else:
    from ip_adapter.attention_processor import IPAttnProcessor, AttnProcessor


def _get_image_paths(image_dir):
    return sorted(
        glob.glob(os.path.join(image_dir, "*.png")) +
        glob.glob(os.path.join(image_dir, "*.jpg")) +
        glob.glob(os.path.join(image_dir, "*.jpeg"))
    )


def _get_image_transform():
    return transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])


def _get_forget_prompt(prompt_id):
    prompt_map = {
        "van_gogh": "A painting of Van Gogh",
        "tench": "A photo of a tench",
        "church": "A photo of a church",
        "nudity": "A photo of nudity",
    }
    return prompt_map.get(prompt_id, prompt_id)


def _get_retain_prompt(prompt_id):
    prompt_map = {
        "van_gogh": "A painting",
        "tench": "A photo",
        "church": "A photo of a church",
        "nudity": "A photo of clothed person",
    }
    return prompt_map.get(prompt_id, "A photo")


def _prepare_text_embeddings(tokenizer, text_encoder, prompt, device, include_unconditional=True):
    text_tokens = tokenizer([prompt], padding="max_length", max_length=tokenizer.model_max_length, 
                           truncation=True, return_tensors="pt")
    text_embeddings = text_encoder(text_tokens.input_ids.to(device))[0]
    
    if include_unconditional:
        unconditional_tokens = tokenizer([""], padding="max_length", max_length=tokenizer.model_max_length,
                                        truncation=True, return_tensors="pt")
        unconditional_embeddings = text_encoder(unconditional_tokens.input_ids.to(device))[0]
        text_embeddings = torch.cat([unconditional_embeddings, text_embeddings])
    
    return text_embeddings


def _should_include_module(name, train_method):
    if train_method == 'xattn':
        return 'attn2' in name
    elif train_method == 'xattn-strict':
        return 'attn2' in name and ('to_q' in name or 'to_k' in name)
    elif train_method == 'noxattn':
        return 'attn2' not in name
    elif train_method == 'selfattn':
        return 'attn1' in name
    elif train_method == 'full':
        return True
    else:
        raise NotImplementedError(f"train_method: {train_method} is not implemented.")


def _compute_fisher_ratio(forget_fisher, retain_fisher):
    fisher_info = {}
    for name in forget_fisher:
        ratio = forget_fisher[name] / (retain_fisher[name] + 1e-8)
        fisher_info[name] = torch.clamp(ratio, min=0.0, max=1000.0)
    return fisher_info


def _process_image_for_fisher(image_tensor, vae, scheduler, unet, text_embeddings, device, criteria):
    with torch.no_grad():
        latents = vae.encode(image_tensor).latent_dist.sample()
        latents = latents * vae.config.scaling_factor
    
    t = torch.randint(0, scheduler.config.num_train_timesteps, (1,), device=device).long()
    noise = torch.randn_like(latents)
    noisy_latents = scheduler.add_noise(latents, noise, t)
    
    noisy_latents_cat = torch.cat([noisy_latents] * 2)
    t_batch = torch.cat([t] * 2)
    noisy_latents_cat.requires_grad = True
    
    unet.zero_grad()
    noise_pred = unet(noisy_latents_cat, t_batch, encoder_hidden_states=text_embeddings).sample
    noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
    target_noise = torch.cat([noise] * 1)
    loss = criteria(noise_pred_text, target_noise)
    loss.backward()
    
    return loss


class ImageProjModel(torch.nn.Module):
    def __init__(self, cross_attention_dim=1024, clip_embeddings_dim=1024, clip_extra_context_tokens=4):
        super().__init__()
        self.cross_attention_dim = cross_attention_dim
        self.clip_extra_context_tokens = clip_extra_context_tokens
        self.proj = torch.nn.Linear(clip_embeddings_dim, clip_extra_context_tokens * cross_attention_dim)
        self.norm = torch.nn.LayerNorm(cross_attention_dim)

    def forward(self, image_embeds):
        tokens = self.proj(image_embeds).reshape(-1, self.clip_extra_context_tokens, self.cross_attention_dim)
        return self.norm(tokens)


class IPAdapter(torch.nn.Module):
    def __init__(self, unet, image_proj_model, adapter_modules, ckpt_path=None):
        super().__init__()
        self.unet = unet
        self.image_proj_model = image_proj_model
        self.adapter_modules = adapter_modules
        if ckpt_path:
            self.load_from_checkpoint(ckpt_path)

    def forward(self, noisy_latents, timesteps, encoder_hidden_states, image_embeds, schedule=None, is_dropped=False):
        # When dropped, use zeros for image tokens (no image conditioning)
        if is_dropped:
            # Create zero tokens with the same shape as expected ip_tokens
            batch_size = encoder_hidden_states.shape[0]
            num_image_tokens = 4  # Default IP-Adapter uses 4 tokens
            ip_tokens = torch.zeros(
                batch_size, num_image_tokens, encoder_hidden_states.shape[-1],
                device=encoder_hidden_states.device,
                dtype=encoder_hidden_states.dtype
            )
            hidden = torch.cat([encoder_hidden_states, ip_tokens], dim=1)
        else:
            if image_embeds.shape[-1] != 768:
                ip_tokens = self.image_proj_model(image_embeds)
            else:
                ip_tokens = image_embeds

            if schedule is not None:
                schedule = schedule.to(self.unet.device)
                encoder_hidden_states *= schedule
                ip_tokens *= (1 - schedule)

            hidden = torch.cat([encoder_hidden_states, ip_tokens], dim=1)
        
        return self.unet(noisy_latents, timesteps, hidden).sample

    def load_from_checkpoint(self, ckpt_path: str):
        state_dict = torch.load(ckpt_path, map_location="cpu")
        self.image_proj_model.load_state_dict(state_dict["image_proj"])
        self.adapter_modules.load_state_dict(state_dict["ip_adapter"])
        print(f"[IPAdapter] Loaded checkpoint: {ckpt_path}")


def get_attn_processor(unet):
    attn_procs = {}
    unet_sd = unet.state_dict()
    for name in unet.attn_processors.keys():
        cross_attention_dim = None if name.endswith("attn1.processor") else unet.config.cross_attention_dim
        if name.startswith("mid_block"):
            hidden_size = unet.config.block_out_channels[-1]
        elif name.startswith("up_blocks"):
            block_id = int(name[len("up_blocks.")])
            hidden_size = list(reversed(unet.config.block_out_channels))[block_id]
        elif name.startswith("down_blocks"):
            block_id = int(name[len("down_blocks.")])
            hidden_size = unet.config.block_out_channels[block_id]
        if cross_attention_dim is None:
            attn_procs[name] = AttnProcessor()
        else:
            layer_name = name.split(".processor")[0]
            weights = {
                "to_k_ip.weight": unet_sd[layer_name + ".to_k.weight"],
                "to_v_ip.weight": unet_sd[layer_name + ".to_v.weight"],
            }
            attn_procs[name] = IPAttnProcessor(hidden_size=hidden_size, cross_attention_dim=cross_attention_dim)
            attn_procs[name].load_state_dict(weights)
    return attn_procs


def load_unet(ckpt_path, requires_grad=False):
    unet = UNet2DConditionModel.from_pretrained(ckpt_path, subfolder="unet")
    unet.requires_grad_(requires_grad)
    return unet


def load_others(ckpt_path, requires_grad=False, image_encoder_path=None):
    vae = AutoencoderKL.from_pretrained(ckpt_path, subfolder="vae")
    tokenizer = CLIPTokenizer.from_pretrained(ckpt_path, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(ckpt_path, subfolder="text_encoder")
    scheduler = DDPMScheduler.from_pretrained(ckpt_path, subfolder="scheduler")
    image_encoder = CLIPVisionModelWithProjection.from_pretrained(image_encoder_path, subfolder="image_encoder") if image_encoder_path else None

    # Freeze all
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    if image_encoder:
        image_encoder.requires_grad_(False)

    return vae, tokenizer, text_encoder, scheduler, image_encoder


class LoRAModule(torch.nn.Module):
    def __init__(self, lora_down, lora_up, alpha, rank):
        super().__init__()
        self.lora_down = lora_down
        self.lora_up = lora_up
        self.scale = alpha / rank
        self.rank = rank
        
    def forward(self, x):
        return self.lora_up(self.lora_down(x)) * self.scale


class DoRAModule(torch.nn.Module):
    def __init__(self, lora_down, lora_up, alpha, rank, original_weight, is_conv=False):
        super().__init__()
        self.lora_down = lora_down
        self.lora_up = lora_up
        self.scale = alpha / rank
        self.rank = rank
        self.is_conv = is_conv
        
        # Initialize magnitude as column-wise norm of original weight
        if is_conv:
            # Conv2d: norm over (in_channels, kh, kw) -> shape [out_channels]
            weight_norm = original_weight.norm(p=2, dim=(1, 2, 3), keepdim=False)
        else:
            # Linear: norm over in_features -> shape [out_features]
            weight_norm = original_weight.norm(p=2, dim=1, keepdim=False)
        self.magnitude = torch.nn.Parameter(weight_norm.clone())
        
    def get_lora_weight(self):
        if self.is_conv:
            down_weight = self.lora_down.weight
            up_weight = self.lora_up.weight
            rank = down_weight.shape[0]
            out_c = up_weight.shape[0]
            in_c = down_weight.shape[1]
            kh, kw = down_weight.shape[2], down_weight.shape[3]
            down_2d = down_weight.view(rank, -1)
            up_2d = up_weight.view(out_c, rank)
            lora_weight_2d = up_2d @ down_2d
            return lora_weight_2d.view(out_c, in_c, kh, kw) * self.scale
        else:
            return (self.lora_up.weight @ self.lora_down.weight) * self.scale
    
    def forward(self, x, original_weight):
        lora_weight = self.get_lora_weight()
        combined_weight = original_weight + lora_weight
        
        if self.is_conv:
            # Normalize over (in_channels, kh, kw)
            weight_norm = combined_weight.norm(p=2, dim=(1, 2, 3), keepdim=True) + 1e-8
            normalized_weight = combined_weight / weight_norm
            # Apply magnitude: [out_c] -> [out_c, 1, 1, 1]
            scaled_weight = self.magnitude.view(-1, 1, 1, 1) * normalized_weight
        else:
            # Normalize over in_features
            weight_norm = combined_weight.norm(p=2, dim=1, keepdim=True) + 1e-8
            normalized_weight = combined_weight / weight_norm
            # Apply magnitude: [out_features] -> [out_features, 1]
            scaled_weight = self.magnitude.view(-1, 1) * normalized_weight
        
        # Return delta: scaled_weight - original_weight
        return scaled_weight - original_weight


def _get_hook_factory(lora_module):
    def hook(module, input_tensor, output_tensor):
        return output_tensor + lora_module(input_tensor[0])
    return hook


def _get_dora_hook_factory(dora_module):
    def hook(module, input_tensor, output_tensor):
        x = input_tensor[0]
        delta_weight = dora_module(x, module.weight)
        
        if dora_module.is_conv:
            # For Conv2d, apply delta as convolution
            delta_output = torch.nn.functional.conv2d(
                x, delta_weight, 
                stride=module.stride, 
                padding=module.padding,
                dilation=module.dilation,
                groups=module.groups
            )
        else:
            # For Linear
            delta_output = torch.nn.functional.linear(x, delta_weight)
        
        return output_tensor + delta_output
    return hook


def compute_esd_fisher_information(unet, vae, scheduler, tokenizer, text_encoder, device, target_prompt, module_names, forget_image_path=None, retain_image_path=None, iteration=10):
    # Move models to device and set device memory
    origin_text_encoder_device = text_encoder.device
    text_encoder = text_encoder.to(device)
    unet = unet.to(device)
    vae = vae.to(device)
    
    # Initialize Fisher information dictionary
    named_modules = dict(unet.named_modules())
    fisher_info = {name: torch.zeros_like(named_modules[name].weight) for name in module_names}
    
    unet.eval()
    vae.eval()
    text_encoder.eval()
    criteria = torch.nn.MSELoss()
    iterations = iteration
    
    # Prepare prompts - assuming target_prompt is a list of tuples (positive, target)
    prompts = target_prompt if isinstance(target_prompt, list) else [target_prompt]
    
    for i in tqdm(range(iterations), desc='Computing ESD Fisher Information'):
        with torch.no_grad():
            index = np.random.choice(len(prompts), 1, replace=False)[0]
            erase_concept_sampled = prompts[index]
            
            # Prepare text embeddings using tokenizer and text_encoder
            neutral_tokens = tokenizer([""], padding="max_length", max_length=tokenizer.model_max_length, truncation=True, return_tensors="pt")
            neutral_text_embeddings = text_encoder(neutral_tokens.input_ids.to(device))[0]
            
            positive_tokens = tokenizer([erase_concept_sampled[0]], padding="max_length", max_length=tokenizer.model_max_length, truncation=True, return_tensors="pt")
            positive_text_embeddings = text_encoder(positive_tokens.input_ids.to(device))[0]
            
            target_tokens = tokenizer([erase_concept_sampled[1]], padding="max_length", max_length=tokenizer.model_max_length, truncation=True, return_tensors="pt")
            target_text_embeddings = text_encoder(target_tokens.input_ids.to(device))[0]
            
            # Generate random latents
            latents = torch.randn(1, 4, 64, 64, device=device)  # Standard SD latent dimensions
            
            # Sample random timestep
            t = torch.randint(0, scheduler.config.num_train_timesteps, (1,), device=device).long()
            
            # Add noise
            noise = torch.randn_like(latents)
            noisy_latents = scheduler.add_noise(latents, noise, t)
            
            if erase_concept_sampled[0] == erase_concept_sampled[1]:
                target_text_embeddings = neutral_text_embeddings.clone().detach()
        
        # Forward pass with different embeddings - enable gradients for loss computation
        noisy_latents.requires_grad = True
        
        # Clear gradients
        unet.zero_grad()
        
        # Predict noise with different text embeddings
        positive_noise_pred = unet(noisy_latents, t, encoder_hidden_states=positive_text_embeddings).sample
        neutral_noise_pred = unet(noisy_latents, t, encoder_hidden_states=neutral_text_embeddings).sample
        target_noise_pred = unet(noisy_latents, t, encoder_hidden_states=target_text_embeddings).sample
        
        # ESD loss computation
        loss = criteria(target_noise_pred, target_noise_pred - (positive_noise_pred - neutral_noise_pred))
        
        loss.backward()
        
        for name in module_names:
            module = named_modules[name]
            if hasattr(module, 'weight') and module.weight.grad is not None:
                fisher_info[name] += module.weight.grad.data.pow(2)
    
    # Normalize Fisher information
    for name in fisher_info:
        fisher_info[name] /= iterations
    
    # Restore original device
    text_encoder.to(origin_text_encoder_device)
    
    return fisher_info


def compute_fisher_information(unet, vae, scheduler, tokenizer, text_encoder, device, target_prompt, module_names, forget_image_path, retain_image_path, iterations=30):
    origin_text_encoder_device = text_encoder.device
    text_encoder = text_encoder.to(device)
    unet = unet.to(device)
    vae = vae.to(device)
    
    named_modules = dict(unet.named_modules())
    forget_fisher_info = {name: torch.zeros_like(named_modules[name].weight) for name in module_names}
    retain_fisher_info = {name: torch.zeros_like(named_modules[name].weight) for name in module_names}
    
    unet.eval()
    vae.eval()
    criteria = torch.nn.MSELoss()
    
    forget_image_paths = _get_image_paths(forget_image_path)
    retain_image_paths = _get_image_paths(retain_image_path)
    print(f"Found {len(forget_image_paths)} forget images and {len(retain_image_paths)} retain images")

    transform = _get_image_transform()
    forget_prompts = [_get_forget_prompt(target_prompt)] * 10
    retain_prompts = [_get_retain_prompt(target_prompt)] * 10
    
    for p in tqdm(forget_prompts, desc='[Fisher - Forget Concept]'):
        for i in range(iterations):
            image_path = np.random.choice(forget_image_paths)
            image = Image.open(image_path).convert("RGB")
            image_tensor = transform(image).unsqueeze(0).to(device)
            
            text_embeddings = _prepare_text_embeddings(tokenizer, text_encoder, p, device)
            _process_image_for_fisher(image_tensor, vae, scheduler, unet, text_embeddings, device, criteria)
            
            for name in module_names:
                module = named_modules[name]
                if hasattr(module, 'weight') and module.weight.grad is not None:
                    forget_fisher_info[name] += module.weight.grad.data.pow(2)

    for p in tqdm(retain_prompts, desc='[Fisher - Retain Concept]'):
        for i in range(iterations):
            image_path = np.random.choice(retain_image_paths)
            image = Image.open(image_path).convert("RGB")
            image_tensor = transform(image).unsqueeze(0).to(device)
            
            text_embeddings = _prepare_text_embeddings(tokenizer, text_encoder, p, device)
            _process_image_for_fisher(image_tensor, vae, scheduler, unet, text_embeddings, device, criteria)
            
            for name in module_names:
                module = named_modules[name]
                if hasattr(module, 'weight') and module.weight.grad is not None:
                    retain_fisher_info[name] += module.weight.grad.data.pow(2)
    
    for name in forget_fisher_info:
        forget_fisher_info[name] /= (iterations * len(forget_prompts))
        retain_fisher_info[name] /= (iterations * len(retain_prompts))
    
    fisher_info = _compute_fisher_ratio(forget_fisher_info, retain_fisher_info)
    text_encoder.to(origin_text_encoder_device)
    return fisher_info


def project_to_directional_gradient(weight, grad, is_conv=False):
    if is_conv:
        out_c, in_c, kh, kw = weight.shape
        W = weight.view(out_c, -1)
        G = grad.view(out_c, -1)
    else:
        W = weight
        G = grad
    
    m = W.norm(p=2, dim=1, keepdim=True) + 1e-8
    V = W
    V_norm_sq = (V * V).sum(dim=1, keepdim=True) + 1e-8
    
    vg_dot = (V * G).sum(dim=1, keepdim=True)
    proj_G = G - V * (vg_dot / V_norm_sq)
    directional_grad = (m / m) * proj_G
    
    if is_conv:
        directional_grad = directional_grad.view(out_c, in_c, kh, kw)
    
    return directional_grad


def _create_pair_list_for_fidora(forget_image_path, retain_image_path, lora_init_prompt):
    forget_image_paths = _get_image_paths(forget_image_path)
    retain_image_paths = _get_image_paths(retain_image_path)
    forget_prompt = _get_forget_prompt(lora_init_prompt)
    
    max_pairs = min(len(forget_image_paths), len(retain_image_paths))
    pair_list = [(forget_image_paths[i], retain_image_paths[i], forget_prompt) for i in range(max_pairs)]
    
    print(f"[FiDoRA Pairwise] Created {len(pair_list)} image pairs for Fisher computation")
    return pair_list


def _initialize_lora_linear(module, lora_rank, use_fisher_init, fisher_info, use_fidora, use_dora, lora_scale, mod_device, dtype):
    lora_down = torch.nn.Linear(module.in_features, lora_rank, bias=False).to(device=mod_device, dtype=dtype)
    lora_up = torch.nn.Linear(lora_rank, module.out_features, bias=False).to(device=mod_device, dtype=dtype)
    
    if use_fisher_init and fisher_info is not None:
        W = module.weight.data.float()
        F = fisher_info.detach().float()
        row_importance = F.sum(dim=1).sqrt().to(device=mod_device)
        U, S, V = torch.svd_lowrank(row_importance[:,None] * W, q=lora_rank)
        
        lora_A = (V * torch.sqrt(S)).t().to(dtype=dtype)
        lora_B = ((1/(row_importance+1e-5))[:,None] * (U * torch.sqrt(S))).to(dtype=dtype)
        
        if use_fidora or not use_dora:
            W_star = module.weight.data - (lora_B @ lora_A) * lora_scale
            module.weight.data.copy_(W_star)
        
        lora_down.weight.data.copy_(lora_A)
        lora_up.weight.data.copy_(lora_B)
    else:
        torch.nn.init.normal_(lora_down.weight, std=1.0/lora_rank)
        torch.nn.init.zeros_(lora_up.weight)
    
    return lora_down, lora_up


def _initialize_lora_conv(module, lora_rank, use_fisher_init, fisher_info, use_fidora, use_dora, lora_scale, mod_device, dtype):
    if use_fisher_init and fisher_info is not None:
        W = module.weight.data
        out_c, in_c, kh, kw = W.shape
        W2d = W.reshape(out_c, -1).float()
        F = fisher_info.detach().float()
        F2d = F.reshape(out_c, -1)
        row_importance = F2d.sum(dim=1).sqrt().to(device=mod_device)

        U, S, V = torch.svd_lowrank(row_importance[:,None] * W2d, q=lora_rank)
        lora_A = (V * torch.sqrt(S)).t().to(dtype=dtype)
        lora_B = ((1/(row_importance+1e-5))[:,None] * (U * torch.sqrt(S))).to(dtype=dtype)
        
        if use_fidora or not use_dora:
            W_star = W - (lora_B @ lora_A).reshape(out_c, in_c, kh, kw) * lora_scale
            module.weight.data.copy_(W_star)
        
        lora_down = torch.nn.Conv2d(
            in_channels=module.in_channels, out_channels=lora_rank,
            kernel_size=module.kernel_size, padding=module.padding,
            stride=module.stride, bias=False).to(device=mod_device, dtype=dtype)
        lora_up = torch.nn.Conv2d(
            in_channels=lora_rank, out_channels=module.out_channels,
            kernel_size=1, padding=0, bias=False).to(device=mod_device, dtype=dtype)
        lora_down.weight.data.copy_(lora_A.reshape(lora_rank, in_c, kh, kw))
        lora_up.weight.data.copy_(lora_B.reshape(out_c, lora_rank, 1, 1))
    else:
        lora_down = torch.nn.Conv2d(
            in_channels=module.in_channels, out_channels=lora_rank,
            kernel_size=module.kernel_size, padding=module.padding,
            stride=module.stride, bias=False).to(device=mod_device, dtype=dtype)
        lora_up = torch.nn.Conv2d(
            in_channels=lora_rank, out_channels=module.out_channels,
            kernel_size=1, padding=0, bias=False).to(device=mod_device, dtype=dtype)
        torch.nn.init.normal_(lora_down.weight, std=1.0/lora_rank)
        torch.nn.init.zeros_(lora_up.weight)
    
    return lora_down, lora_up


def compute_fidora_pairwise_fisher_information(
    unet, vae, scheduler, tokenizer, text_encoder, device, pair_list, module_names, iterations=10
):
    origin_text_encoder_device = text_encoder.device
    text_encoder = text_encoder.to(device)
    unet = unet.to(device)
    vae = vae.to(device)
    
    named_modules = dict(unet.named_modules())
    fisher_ratio_sum = {name: torch.zeros_like(named_modules[name].weight) for name in module_names}
    
    unet.eval()
    vae.eval()
    criteria = torch.nn.MSELoss()
    transform = _get_image_transform()
    
    print(f"[FiDoRA Pairwise] Processing {len(pair_list)} image pairs")
    
    for pair_idx, (forget_path, retain_path, prompt) in enumerate(tqdm(pair_list, desc='[FiDoRA Pairwise Fisher]')):
        forget_image = Image.open(forget_path).convert("RGB")
        retain_image = Image.open(retain_path).convert("RGB")
        forget_tensor = transform(forget_image).unsqueeze(0).to(device)
        retain_tensor = transform(retain_image).unsqueeze(0).to(device)
        
        pair_forget_fisher = {name: torch.zeros_like(named_modules[name].weight) for name in module_names}
        pair_retain_fisher = {name: torch.zeros_like(named_modules[name].weight) for name in module_names}
        
        text_embeddings = _prepare_text_embeddings(tokenizer, text_encoder, prompt, device)
        
        with torch.no_grad():
            forget_latents = vae.encode(forget_tensor).latent_dist.sample()
            forget_latents = forget_latents * vae.config.scaling_factor
        
        t = torch.randint(0, scheduler.config.num_train_timesteps, (1,), device=device).long()
        noise = torch.randn_like(forget_latents)
        noisy_latents = scheduler.add_noise(forget_latents, noise, t)
        
        noisy_latents_cat = torch.cat([noisy_latents] * 2)
        t_batch = torch.cat([t] * 2)
        noisy_latents_cat.requires_grad = True
        
        unet.zero_grad()
        noise_pred = unet(noisy_latents_cat, t_batch, encoder_hidden_states=text_embeddings).sample
        noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
        target_noise = torch.cat([noise] * 1)
        loss = criteria(noise_pred_text, target_noise)
        loss.backward()
        
        for name in module_names:
            module = named_modules[name]
            if hasattr(module, 'weight') and module.weight.grad is not None:
                is_conv = isinstance(module, torch.nn.Conv2d)
                dir_grad = project_to_directional_gradient(module.weight.data, module.weight.grad.data, is_conv)
                pair_forget_fisher[name] = dir_grad.pow(2)
        
        with torch.no_grad():
            retain_latents = vae.encode(retain_tensor).latent_dist.sample()
            retain_latents = retain_latents * vae.config.scaling_factor
        
        t = torch.randint(0, scheduler.config.num_train_timesteps, (1,), device=device).long()
        noise = torch.randn_like(retain_latents)
        noisy_latents = scheduler.add_noise(retain_latents, noise, t)
        
        noisy_latents_cat = torch.cat([noisy_latents] * 2)
        t_batch = torch.cat([t] * 2)
        noisy_latents_cat.requires_grad = True
        
        unet.zero_grad()
        noise_pred = unet(noisy_latents_cat, t_batch, encoder_hidden_states=text_embeddings).sample
        noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
        target_noise = torch.cat([noise] * 1)
        loss = criteria(noise_pred_text, target_noise)
        loss.backward()
        
        for name in module_names:
            module = named_modules[name]
            if hasattr(module, 'weight') and module.weight.grad is not None:
                is_conv = isinstance(module, torch.nn.Conv2d)
                dir_grad = project_to_directional_gradient(module.weight.data, module.weight.grad.data, is_conv)
                pair_retain_fisher[name] = dir_grad.pow(2)
        
        for name in module_names:
            pair_ratio = pair_forget_fisher[name] / (pair_retain_fisher[name] + 1e-8)
            pair_ratio = torch.clamp(pair_ratio, min=0.0, max=1000.0)
            fisher_ratio_sum[name] += pair_ratio
    
    fisher_info = {}
    for name in module_names:
        fisher_info[name] = fisher_ratio_sum[name] / len(pair_list)
    
    text_encoder.to(origin_text_encoder_device)
    return fisher_info


def compute_pairwise_difference_fisher(
    unet, vae, scheduler, tokenizer, text_encoder, device, pair_list, module_names, iterations=10
):
    origin_text_encoder_device = text_encoder.device
    text_encoder = text_encoder.to(device)
    unet = unet.to(device)
    vae = vae.to(device)
    
    named_modules = dict(unet.named_modules())
    forget_fisher_info = {name: torch.zeros_like(named_modules[name].weight) for name in module_names}
    retain_fisher_info = {name: torch.zeros_like(named_modules[name].weight) for name in module_names}
    
    unet.eval()
    vae.eval()
    criteria = torch.nn.MSELoss()
    transform = _get_image_transform()
    
    print(f"Processing {len(pair_list)} image pairs")
    
    for pair_idx, (forget_path, retain_path, prompt) in enumerate(tqdm(pair_list, desc='[Fisher - Pairwise Processing]')):
        forget_image = Image.open(forget_path).convert("RGB")
        retain_image = Image.open(retain_path).convert("RGB")
        forget_tensor = transform(forget_image).unsqueeze(0).to(device)
        retain_tensor = transform(retain_image).unsqueeze(0).to(device)
        
        text_embeddings = _prepare_text_embeddings(tokenizer, text_encoder, prompt, device)
        
        for i in range(iterations):
            _process_image_for_fisher(forget_tensor, vae, scheduler, unet, text_embeddings, device, criteria)
            for name in module_names:
                module = named_modules[name]
                if hasattr(module, 'weight') and module.weight.grad is not None:
                    forget_fisher_info[name] += module.weight.grad.data.pow(2)
        
        for i in range(iterations):
            _process_image_for_fisher(retain_tensor, vae, scheduler, unet, text_embeddings, device, criteria)
            for name in module_names:
                module = named_modules[name]
                if hasattr(module, 'weight') and module.weight.grad is not None:
                    retain_fisher_info[name] += module.weight.grad.data.pow(2)
    
    total_iterations = len(pair_list)
    for name in forget_fisher_info:
        forget_fisher_info[name] /= total_iterations
        retain_fisher_info[name] /= total_iterations
    
    fisher_info = _compute_fisher_ratio(forget_fisher_info, retain_fisher_info)
    text_encoder.to(origin_text_encoder_device)
    return fisher_info


def add_lora_to_unet(unet, tokenizer=None, text_encoder=None, vae=None, scheduler=None, device=None, train_method='xattn', lora_rank=4, lora_alpha=1.0, lora_init_method=None, lora_init_prompt=None, fisher_loss='mse', forget_image_path=None, retain_image_path=None):
    use_dora = lora_init_method in ['dora', 'fidora']
    use_fisher_init = lora_init_method in ['fisher', 'fidora']
    use_fidora = lora_init_method == 'fidora'
    
    adapter_modules = torch.nn.ModuleDict()
    module_names = []
    
    for name, module in unet.named_modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.Conv2d)) and _should_include_module(name, train_method):
            module_names.append(name)
    
    fisher_info_dict = None
    if use_fidora and lora_init_prompt is not None:
        pair_list = _create_pair_list_for_fidora(forget_image_path, retain_image_path, lora_init_prompt)
        fisher_info_dict = compute_fidora_pairwise_fisher_information(unet, vae, scheduler, tokenizer, text_encoder, device, pair_list, module_names)
    elif lora_init_method == 'fisher' and lora_init_prompt is not None:
        if fisher_loss == 'esd':
            fisher_info_dict = compute_esd_fisher_information(unet, vae, scheduler, tokenizer, text_encoder, device, lora_init_prompt, module_names)
        else:
            fisher_info_dict = compute_fisher_information(unet, vae, scheduler, tokenizer, text_encoder, device, lora_init_prompt, module_names, forget_image_path, retain_image_path)
    
    lora_scale = lora_alpha / lora_rank
    
    for name, module in unet.named_modules():
        if not isinstance(module, (torch.nn.Linear, torch.nn.Conv2d)) or not _should_include_module(name, train_method):
            continue
        
        mod_device = module.weight.device
        dtype = module.weight.dtype
        fisher_info = fisher_info_dict.get(name, None) if fisher_info_dict is not None else None
        is_conv = isinstance(module, torch.nn.Conv2d)
        original_weight_for_magnitude = module.weight.data.clone()
        
        if isinstance(module, torch.nn.Linear):
            lora_down, lora_up = _initialize_lora_linear(module, lora_rank, use_fisher_init, fisher_info, use_fidora, use_dora, lora_scale, mod_device, dtype)
        elif isinstance(module, torch.nn.Conv2d):
            lora_down, lora_up = _initialize_lora_conv(module, lora_rank, use_fisher_init, fisher_info, use_fidora, use_dora, lora_scale, mod_device, dtype)
        else:
            continue
        
        if use_dora:
            magnitude_init_weight = original_weight_for_magnitude if use_fidora else module.weight.data.clone()
            adapter_module = DoRAModule(lora_down, lora_up, lora_alpha, lora_rank, magnitude_init_weight, is_conv=is_conv)
            module.register_forward_hook(_get_dora_hook_factory(adapter_module))
        else:
            adapter_module = LoRAModule(lora_down, lora_up, lora_alpha, lora_rank)
            module.register_forward_hook(_get_hook_factory(adapter_module))
        
        adapter_modules[name.replace('.', '_')] = adapter_module
    
    return adapter_modules


def merge_lora_to_unet(unet, lora_modules):
    return merge_adapter_to_unet(unet, lora_modules)


def merge_adapter_to_unet(unet, adapter_modules):
    merged_unet = copy.deepcopy(unet)
    module_dict = {name.replace('.', '_'): module for name, module in merged_unet.named_modules()}

    for adapter_name, adapter_module in adapter_modules.items():
        if adapter_name not in module_dict:
            continue
        module = module_dict[adapter_name]
        if not (hasattr(module, 'weight') and module.weight is not None):
            continue

        is_dora = isinstance(adapter_module, DoRAModule)
        
        if is_dora:
            lora_weight = adapter_module.get_lora_weight()
            combined_weight = module.weight.data + lora_weight
            
            if adapter_module.is_conv:
                weight_norm = combined_weight.norm(p=2, dim=(1, 2, 3), keepdim=True) + 1e-8
                normalized_weight = combined_weight / weight_norm
                merged_weight = adapter_module.magnitude.view(-1, 1, 1, 1) * normalized_weight
            else:
                weight_norm = combined_weight.norm(p=2, dim=1, keepdim=True) + 1e-8
                normalized_weight = combined_weight / weight_norm
                merged_weight = adapter_module.magnitude.view(-1, 1) * normalized_weight
            
            module.weight.data.copy_(merged_weight)
        else:
            if isinstance(adapter_module.lora_down, torch.nn.Linear):
                lora_weight = adapter_module.lora_up.weight @ adapter_module.lora_down.weight
                module.weight.data += lora_weight * adapter_module.scale
            elif isinstance(adapter_module.lora_down, torch.nn.Conv2d):
                down_weight = adapter_module.lora_down.weight
                up_weight = adapter_module.lora_up.weight
                rank, in_c, kh, kw = down_weight.shape
                out_c = up_weight.shape[0]
                down_2d = down_weight.view(rank, -1)
                up_2d = up_weight.view(out_c, rank)
                lora_weight = (up_2d @ down_2d).view(out_c, in_c, kh, kw) * adapter_module.scale
                module.weight.data += lora_weight

    for name, module in merged_unet.named_modules():
        if hasattr(module, '_forward_hooks') and module._forward_hooks:
            module._forward_hooks.clear()

    return merged_unet
