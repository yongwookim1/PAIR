import torch

def denoise_to_text_timestep(unet, text_embeddings, t_idx, start_code, noise_scheduler):
    latents = start_code
    timesteps = noise_scheduler.timesteps 
    
    for i in range(t_idx + 1):
        step = timesteps[i]
        t_tensor = torch.tensor([step], dtype=torch.long, device=unet.device)
        with torch.no_grad():
            noise_pred = unet(latents, t_tensor, encoder_hidden_states=text_embeddings).sample
        latents = noise_scheduler.step(noise_pred, t_tensor, latents).prev_sample        
    return latents

def predict_text_t_noise(z, t_ddpm, unet, text_embeddings):
    noise_pred = unet(
                z.to(unet.device),
                t_ddpm.to(unet.device),
                encoder_hidden_states=text_embeddings.to(unet.device),
                return_dict=False,
            )[0]
    return noise_pred

def predict_image_t_noise(z, t_ddpm, unet, text_embedding, ip_adapter, image_embeds, schedule=None, is_dropped=False):
    noise_pred = ip_adapter(z.to(unet.device), t_ddpm.to(unet.device), text_embedding.to(unet.device), image_embeds.to(unet.device), schedule, is_dropped)

    return noise_pred


def set_scheduler_device(scheduler, device):
    if hasattr(scheduler, 'betas') and scheduler.betas is not None:
        scheduler.betas = scheduler.betas.to(device)
    if hasattr(scheduler, 'alphas') and scheduler.alphas is not None:
        scheduler.alphas = scheduler.alphas.to(device)
    if hasattr(scheduler, 'alphas_cumprod') and scheduler.alphas_cumprod is not None:
        scheduler.alphas_cumprod = scheduler.alphas_cumprod.to(device)
    if hasattr(scheduler, 'one') and scheduler.one is not None:
        scheduler.one = scheduler.one.to(device)
    if hasattr(scheduler, 'timesteps') and scheduler.timesteps is not None:
        scheduler.timesteps = scheduler.timesteps.to(device)
