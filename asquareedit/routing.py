from pathlib import Path
import re

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F


# The router outputs and the packed adapters share this order.
BRANCHES = tuple(f"expert_{index}" for index in range(5))
ANCHOR_GUIDED = "anchor_guided"
EXPERTS_FILE = "experts.safetensors"
ROUTER_FILE = "router.safetensors"
RANK = 256
TARGET = re.compile(
    r"x_embedder"
    r"|transformer_blocks\.\d+\.(norm1\.linear|attn\.(to_[kqv]|to_out\.0)|ff\.net\.2)"
    r"|single_transformer_blocks\.\d+\.(norm\.linear|proj_mlp|proj_out|attn\.(to_[kqv]|to_out))"
)


class Router(nn.Module):
    def __init__(self):
        super().__init__()
        self.pre_scalar = nn.Linear(4096, 384)
        self.pre_expert = nn.Linear(4096, 384)
        self.scalar_head = nn.Linear(384, 1)
        self.expert_head = nn.Linear(384, len(BRANCHES) - 1)

    def logits(self, features):
        scalar_logit = self.scalar_head(F.silu(self.pre_scalar(features)))
        expert_logits = self.expert_head(F.silu(self.pre_expert(features)))
        return torch.cat((scalar_logit, expert_logits), dim=-1)

    def forward(self, features):
        return self.logits(features).argmax(dim=-1)


def anchor_weights(logits):
    """Mix the anchor with assistants scoring above it, keeping at least the best assistant."""
    anchor, assistants = logits[:, :1], logits[:, 1:]
    selected = assistants > anchor
    selected.scatter_(1, assistants.argmax(dim=1, keepdim=True), True)
    active = torch.cat((torch.ones_like(anchor, dtype=torch.bool), selected), dim=1)
    return logits.float().masked_fill(~active, -torch.inf).softmax(dim=1)


class RoutedLinear(nn.Module):
    def __init__(self, base, router, a, b, name, routing="top1"):
        super().__init__()
        if a.shape != (len(BRANCHES), RANK, base.in_features) or b.shape != (len(BRANCHES), base.out_features, RANK):
            raise ValueError(f"Incompatible packed dimensions at {name}: {tuple(a.shape)}, {tuple(b.shape)}")
        self.base = base
        self.router = router
        self.register_buffer("down", a.transpose(1, 2).to(base.weight).contiguous())
        self.register_buffer("up", b.transpose(1, 2).to(base.weight).contiguous())
        self.routing = routing
        self.active = 0
        self.mixture = ()

    def forward(self, x):
        flat = x.reshape(-1, self.base.in_features)
        result = self.base(x)
        for index, weight in self.mixture or ((self.active, 1.0),):
            compressed = flat @ self.down[index]
            if self.mixture:
                compressed = compressed * weight
            residual = compressed @ self.up[index]
            result = result + residual.reshape_as(result)
        return result


def check_keys(handle, expected, filename):
    actual = set(handle.keys())
    if actual != expected:
        missing = sorted(expected - actual)[:3]
        extra = sorted(actual - expected)[:3]
        raise ValueError(f"{filename}: incompatible checkpoint. Missing {missing}, unexpected {extra}")


def check_branch_order(order, scalar_name, filename):
    # Older checkpoints use the name of their single-output head for the first slot.
    legacy_order = (scalar_name, *BRANCHES[1:])
    if order not in (",".join(BRANCHES), ",".join(legacy_order)):
        raise ValueError(f"{filename}: incompatible routing order")


def router_checkpoint_layout(store, targets, filename):
    """Match the single-output head by shape and validate the stored keys for every layer."""
    prefix = next(iter(targets)) + "."
    suffix = "_head.weight"
    scalar_names = [
        key[len(prefix):-len(suffix)] for key in store.keys()
        if key.startswith(prefix) and key.endswith(suffix) and store.get_slice(key).get_shape()[:1] == [1]
    ]
    if len(scalar_names) != 1 or scalar_names[0] in ("expert", *BRANCHES[1:]):
        raise ValueError(f"{filename}: expected one distinct single-output router head at {prefix[:-1]}")
    scalar_name = scalar_names[0]
    with torch.device("meta"):
        keys = {key: key.replace("scalar", scalar_name) for key in Router().state_dict()}
    check_keys(store, {f"{name}.{key}" for name in targets for key in keys.values()}, filename)
    order = (store.metadata() or {}).get("branch_order")
    if order is not None:
        check_branch_order(order, scalar_name, filename)
    return keys, scalar_name


def install_routers(transformer, weights_dir: Path):
    """Validate checkpoint keys against the backbone and attach a router to each target."""
    targets = {name: module for name, module in transformer.named_modules()
               if isinstance(module, nn.Linear) and TARGET.fullmatch(name)}
    if not targets:
        raise ValueError("The backbone has no matching FLUX Fill linear layers.")

    expert_keys = {f"transformer.{name}.lora_{part}.weight" for name in targets for part in ("A", "B")}
    with (
        safe_open(str(weights_dir / EXPERTS_FILE), framework="pt", device="cpu") as experts,
        safe_open(str(weights_dir / ROUTER_FILE), framework="pt", device="cpu") as routers,
    ):
        router_keys, scalar_name = router_checkpoint_layout(routers, targets, ROUTER_FILE)
        metadata = experts.metadata() or {}
        check_branch_order(metadata.get("branch_order"), scalar_name, EXPERTS_FILE)
        routing = metadata.get("routing", "top1")
        if routing not in ("top1", ANCHOR_GUIDED) or (routers.metadata() or {}).get("routing", "top1") != routing:
            raise ValueError("The checkpoints must use the same supported routing rule.")
        check_keys(experts, expert_keys, EXPERTS_FILE)
        layers = []
        for name, base in targets.items():
            with torch.device("meta"):
                router = Router()
            state = {key: routers.get_tensor(f"{name}.{stored}").to(base.weight)
                     for key, stored in router_keys.items()}
            router.load_state_dict(state, assign=True)
            prefix = f"transformer.{name}"
            a = experts.get_tensor(f"{prefix}.lora_A.weight")
            b = experts.get_tensor(f"{prefix}.lora_B.weight")
            layers.append(RoutedLinear(base, router, a, b, name, routing).eval())
    for name, layer in zip(targets, layers):
        parent, _, attr = name.rpartition(".")
        setattr(transformer.get_submodule(parent), attr, layer)
    return layers


def select_routes(layers, prompt_embeds):
    """Compute the reference-conditioned routing once for all denoising steps."""
    if prompt_embeds.shape[0] != 1:
        raise ValueError("Routing expects a single reference image.")
    features = prompt_embeds.mean(dim=1)
    if layers[0].routing == ANCHOR_GUIDED:
        weights = torch.cat([anchor_weights(layer.router.logits(features)) for layer in layers])
        for layer, row in zip(layers, weights.to(features.dtype).tolist()):
            layer.mixture = tuple((index, value) for index, value in enumerate(row) if value)
    else:
        choices = torch.cat([layer.router(features) for layer in layers]).tolist()
        for layer, choice in zip(layers, choices):
            layer.active = choice
