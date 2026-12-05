"""Run one A²-Edit reference-guided edit."""

import argparse
from pathlib import Path

from asquareedit import FILL_MODEL, REDUX_MODEL


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--reference", type=Path, required=True, help="RGB image of the reference object")
    parser.add_argument("--reference-mask", type=Path, required=True, help="White marks the reference object")
    parser.add_argument("--target", type=Path, required=True, help="RGB image to edit")
    parser.add_argument("--target-mask", type=Path, required=True, help="White marks the edit region")
    parser.add_argument("--output", type=Path, default=Path("result.png"), help="Output image path")
    parser.add_argument("--weights-dir", type=Path,
                        default=Path(__file__).resolve().parent.parent / "ASquareEdit-weights",
                        help="Directory containing router.safetensors and experts.safetensors")
    parser.add_argument("--fill-model", default=FILL_MODEL,
                        help="FLUX Fill Diffusers directory or Hub ID")
    parser.add_argument("--redux-model", default=REDUX_MODEL,
                        help="FLUX Redux Diffusers directory or Hub ID")
    parser.add_argument("--seed", type=int, default=666, help="Noise seed")
    parser.add_argument("--size", type=int, default=768, help="Side of each panel in pixels (multiple of 16)")
    parser.add_argument("--steps", type=int, default=50, help="Number of denoising steps")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda", help="Execution device")
    args = parser.parse_args()
    if args.size < 16 or args.size % 16:
        parser.error("--size must be a positive multiple of 16.")
    if args.steps <= 0:
        parser.error("--steps must be positive.")

    import torch
    from asquareedit.images import prepare_inputs
    from asquareedit.routing import EXPERTS_FILE, ROUTER_FILE, install_routers, select_routes

    paths = [
        args.reference, args.reference_mask, args.target, args.target_mask,
        args.weights_dir / EXPERTS_FILE, args.weights_dir / ROUTER_FILE,
    ]
    for path in paths:
        if not path.is_file():
            parser.error(f"File not found: {path}")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Choose a CUDA host or pass --device cpu.")
    if args.device == "cuda" and not torch.cuda.is_bf16_supported():
        parser.error("This checkpoint uses bfloat16. Select a GPU with bfloat16 support or pass --device cpu.")

    try:
        inputs = prepare_inputs(args.reference, args.reference_mask, args.target, args.target_mask, args.size)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    from diffusers import FluxFillPipeline, FluxPriorReduxPipeline

    dtype = torch.bfloat16 if args.device == "cuda" else torch.float32
    # Redux provides both prompt embeddings, so Fill can omit the text encoders.
    with torch.inference_mode():
        fill = FluxFillPipeline.from_pretrained(
            args.fill_model, torch_dtype=dtype,
            text_encoder=None, text_encoder_2=None, tokenizer=None, tokenizer_2=None,
        ).to(args.device)
        layers = install_routers(fill.transformer, args.weights_dir)
        fill.transformer.eval()

        redux = FluxPriorReduxPipeline.from_pretrained(args.redux_model, torch_dtype=dtype).to(args.device)
        conditioning = redux(inputs.reference)
        select_routes(layers, conditioning.prompt_embeds)
        generator = torch.Generator(device=args.device).manual_seed(args.seed)
        generated = fill(
            image=inputs.canvas, mask_image=inputs.mask,
            width=inputs.canvas.width, height=inputs.canvas.height,
            num_inference_steps=args.steps, max_sequence_length=512,
            guidance_scale=30.0, generator=generator, **conditioning,
        ).images[0]

    result = inputs.restore(generated)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.save(args.output)
    print(f"Saved {result.width} × {result.height} image to {args.output}")


if __name__ == "__main__":
    main()
