"""Save training outputs directly in the two formats accepted by inference."""

from contextlib import contextmanager
import json
import math
from pathlib import Path
import struct
from tempfile import NamedTemporaryFile

import torch
from safetensors import safe_open

from asquareedit.routing import (
    ANCHOR_GUIDED, BRANCHES, EXPERTS_FILE, RANK, ROUTER_FILE, check_keys, router_checkpoint_layout,
)


@contextmanager
def atomic_output(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix="." + path.name + "-", delete=False) as temp:
        temporary = Path(temp.name)
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def initialize_routers(layers, checkpoint):
    with safe_open(str(checkpoint), framework="pt", device="cpu") as store:
        keys, _ = router_checkpoint_layout(store, layers, Path(checkpoint).name)
        for name, layer in layers.items():
            layer.router.load_state_dict({key: store.get_tensor(f"{name}.{stored}") for key, stored in keys.items()})


def save_router(layers, directory):
    state = {name + "." + key: tensor
             for name, layer in layers.items() for key, tensor in layer.router.state_dict().items()}
    path = Path(directory) / ROUTER_FILE
    return write_bf16(path, {key: tensor.shape for key, tensor in state.items()},
                      {"format": "pt", "routing": ANCHOR_GUIDED}, lambda key: (state[key],))


def bf16_header(shapes, metadata):
    header = {"__metadata__": metadata}
    offset = 0
    for key, shape in shapes.items():
        end = offset + math.prod(shape) * 2
        header[key] = {"dtype": "BF16", "shape": tuple(shape), "data_offsets": [offset, end]}
        offset = end
    data = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return data + b" " * (-len(data) % 8)


def write_bf16(path, shapes, metadata, tensors):
    """Transfer to CPU and write one matrix at a time, including for a CUDA model."""
    header = bf16_header(shapes, metadata)
    with atomic_output(path) as temp:
        with temp.open("wb") as dest:
            dest.write(struct.pack("<Q", len(header)))
            dest.write(header)
            for key, shape in shapes.items():
                start = dest.tell()
                for tensor in tensors(key):
                    matrix = tensor.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
                    dest.write(memoryview(matrix.view(torch.uint8).numpy()).cast("B"))
                if dest.tell() - start != math.prod(shape) * 2:
                    raise ValueError(f"Incorrect tensor size for {key}")
        with safe_open(str(temp), framework="pt", device="cpu") as saved:
            check_keys(saved, set(shapes), path.name)
            if saved.metadata() != metadata:
                raise ValueError(f"Incorrect metadata for {path.name}")
    return path


def save_joint_experts(layers, output):
    weights, shapes = {}, {}
    for name, layer in layers.items():
        expected = (("A", layer.a, (len(BRANCHES), RANK, layer.base.in_features)),
                    ("B", layer.b, (len(BRANCHES), layer.base.out_features, RANK)))
        for part, tensor, shape in expected:
            key = f"transformer.{name}.lora_{part}.weight"
            if tuple(tensor.shape) != shape:
                raise ValueError(f"Incorrect packed dimensions for {key}")
            weights[key] = tensor
            shapes[key] = shape
    packed = {key: shapes[key] for key in sorted(shapes)}
    metadata = {"format": "pt", "routing": ANCHOR_GUIDED, "branch_order": ",".join(BRANCHES)}
    return write_bf16(Path(output) / EXPERTS_FILE, packed, metadata, lambda key: weights[key].unbind(0))
