"""Training objectives compatible with the published FLUX Fill adapters."""

import torch
from PIL import Image
from torch.nn import functional as F


def load_redux(model_id, dtype, device):
    from diffusers import FluxPriorReduxPipeline

    redux = FluxPriorReduxPipeline.from_pretrained(model_id, torch_dtype=dtype).to(device)
    for module in (redux.image_encoder, redux.image_embedder):
        module.requires_grad_(False).eval()
    return redux


@torch.no_grad()
def encode_references(redux, images):
    # Redux combines multiple reference images for one edit when passed a list.
    # Encode each training example separately to preserve its own condition.
    conditions = [redux(Image.fromarray(image.cpu().numpy())) for image in images]
    return (torch.cat([cond.prompt_embeds for cond in conditions]),
            torch.cat([cond.pooled_prompt_embeds for cond in conditions]))


def load_fill_model(model_id, dtype, device, checkpointing):
    from diffusers import FluxFillPipeline

    fill = FluxFillPipeline.from_pretrained(model_id, torch_dtype=dtype, text_encoder=None,
                                            text_encoder_2=None, tokenizer=None, tokenizer_2=None).to(device)
    fill.vae.requires_grad_(False).eval()
    transformer = fill.transformer
    transformer.requires_grad_(False)
    if checkpointing:
        transformer.enable_gradient_checkpointing()
    transformer.train()
    return fill


def make_optimizer(parameters, name, lr):
    if name == "prodigy":
        from prodigyopt import Prodigy
        return Prodigy(parameters, lr=lr, weight_decay=0.01,
                       use_bias_correction=True, safeguard_warmup=True)
    return torch.optim.AdamW(parameters, lr=lr, foreach=False)


def editing_loss(transformer, fill, canvas, mask, prompt, pooled):
    with torch.no_grad():
        device, dtype = prompt.device, fill.vae.dtype
        image = canvas.to(device=device, dtype=dtype) / 127.5 - 1
        mask = mask.to(device=device, dtype=dtype)
        latents = fill.vae.encode(image).latent_dist.sample()
        latents = (latents - fill.vae.config.shift_factor) * fill.vae.config.scaling_factor
        batch, channels, height, width = latents.shape
        clean = fill._pack_latents(latents, batch, channels, height, width)
        image_ids = fill._prepare_latent_image_ids(batch, height // 2, width // 2, device, dtype)
        text_ids = torch.zeros(prompt.shape[1], 3, device=device, dtype=dtype)
        mask_tokens, source_tokens = fill.prepare_mask_latents(
            mask, image * (1 - mask), batch, channels, 1, *image.shape[-2:], dtype, device, None)
        noise = torch.randn_like(clean)
        time = torch.randn(batch, device=device, dtype=torch.float32).sigmoid()
        # Under autocast the VAE can sample FP32 latents even with BF16 weights.
        noisy = torch.lerp(clean.float(), noise.float(), time[:, None, None]).to(dtype)
        hidden = torch.cat((noisy, source_tokens, mask_tokens), dim=-1)
        guidance = torch.ones_like(time) if fill.transformer.config.guidance_embeds else None
    prediction = transformer(hidden_states=hidden, timestep=time, guidance=guidance,
                             pooled_projections=pooled, encoder_hidden_states=prompt,
                             txt_ids=text_ids, img_ids=image_ids, return_dict=False)[0]
    return F.mse_loss(prediction.float(), noise.float() - clean.float())
