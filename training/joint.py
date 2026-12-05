"""Learn routed adapters directly from the FLUX Fill editing loss."""

import torch
from accelerate.utils import set_seed
from torch import nn
from torch.nn import functional as F

from asquareedit.routing import BRANCHES, RANK, TARGET, Router, anchor_weights
from training.checkpoints import initialize_routers, save_joint_experts, save_router
from training.data import canvas_mask, training_batches
from training.models import editing_loss, encode_references, load_fill_model, make_optimizer


class PackedExpertLinear(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base.requires_grad_(False)
        options = {"device": base.weight.device, "dtype": torch.float32}
        self.a = nn.Parameter(torch.empty(len(BRANCHES), RANK, base.in_features, **options))
        self.b = nn.Parameter(torch.zeros(len(BRANCHES), base.out_features, RANK, **options))
        nn.init.normal_(self.a, std=1 / RANK)
        with torch.device(base.weight.device):
            self.router = Router()
        self.reference_features = None

    def forward(self, inputs):
        weights = anchor_weights(self.router.logits(self.reference_features))
        result = self.base(inputs)
        broadcast = (-1,) + (1,) * (inputs.ndim - 1)
        for down, up, weight in zip(self.a.unbind(), self.b.unbind(), weights.unbind(dim=1)):
            compressed = F.linear(inputs, down)
            scaled = compressed * weight.to(compressed.dtype).reshape(broadcast)
            result = result + F.linear(scaled, up)
        return result


def attach_experts(transformer):
    layers = {}
    for name, base in list(transformer.named_modules()):
        if isinstance(base, nn.Linear) and TARGET.fullmatch(name):
            layer = PackedExpertLinear(base)
            parent, _, attribute = name.rpartition(".")
            setattr(transformer.get_submodule(parent), attribute, layer)
            layers[name] = layer
    if not layers:
        raise ValueError("The Fill transformer has no matching expert layers")
    return layers


def train_joint(args, acc, redux, dataset, dtype, output):
    fill = load_fill_model(args.fill_model, dtype, acc.device, not args.no_checkpointing)
    layers = attach_experts(fill.transformer)
    if args.init_router is not None:
        initialize_routers(layers, args.init_router)
    experts = [p for layer in layers.values() for p in (layer.a, layer.b)]
    routers = [p for layer in layers.values() for p in layer.router.parameters()]
    lr = args.lr or (1.0 if args.optimizer == "prodigy" else 0.0001)
    expert_opt = make_optimizer(experts, args.optimizer, lr)
    router_opt = make_optimizer(routers, "adamw", args.router_lr)
    model, expert_opt, router_opt = acc.prepare(fill.transformer, expert_opt, router_opt)
    batches = training_batches(dataset, args.batch_size, args.workers, args.seed, acc.process_index, acc.num_processes)
    set_seed(args.seed, device_specific=True)
    acc.print(f"Joint training: {len(dataset)} pairs, {len(layers)} adapted layers, "
              f"{acc.num_processes} process(es)", flush=True)
    for step in range(args.steps):
        total = torch.zeros((), device=acc.device)
        for _ in range(args.accumulate):
            with acc.accumulate(model):
                batch = next(batches)
                prompt, pooled = encode_references(redux, batch["reference"])
                features = prompt.mean(dim=1).float()
                # Checkpointed FLUX blocks reuse this reference during backward.
                for layer in layers.values():
                    layer.reference_features = features
                mask = canvas_mask(batch["mask"], args.mask_mode, step, args.steps)
                with acc.autocast():
                    loss = editing_loss(model, fill, batch["canvas"], mask, prompt, pooled)
                if not torch.isfinite(loss).item():
                    raise FloatingPointError(f"Non-finite editing loss at update {step + 1}")
                acc.backward(loss)
                expert_opt.step()
                router_opt.step()
                expert_opt.zero_grad()
                router_opt.zero_grad()
                total += loss.detach().float() / args.accumulate
        if step == 0 or step + 1 == args.steps or (step + 1) % 10 == 0:
            mean_loss = acc.reduce(total, reduction="mean").item()
            acc.print(f"joint update {step + 1}/{args.steps} editing loss={mean_loss:.6f}", flush=True)
    if acc.is_main_process:
        save_joint_experts(layers, output)
        save_router(layers, output)
