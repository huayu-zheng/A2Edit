"""Regression checks for common data, crop boundaries and inference weight layout."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file
import torch
from torch import nn

from asquareedit.images import _bounds, _target_box, prepare_inputs
from asquareedit.routing import ANCHOR_GUIDED, BRANCHES, RANK, Router, anchor_weights, install_routers, select_routes
from training.checkpoints import initialize_routers, save_joint_experts, save_router
from training.data import EditDataset, PARTS, annealed_mask_mode, canvas_mask, training_batches
from training.joint import attach_experts
from training.models import editing_loss
from train import check_cuda_workers, publish_weights


class TrainingContracts(unittest.TestCase):
    def test_publishing_weights_preserves_existing_results(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            output = root / "weights"
            output.mkdir()
            stage = root / "first"
            stage.mkdir()
            (stage / "result").write_bytes(b"first")
            publish_weights(stage, output)
            later = root / "second"
            later.mkdir()
            (later / "result").write_bytes(b"second")
            with self.assertRaises(OSError):
                publish_weights(later, output)
            self.assertEqual((output / "result").read_bytes(), b"first")
            self.assertEqual((later / "result").read_bytes(), b"second")

    def test_bf16_fill_accepts_fp32_vae_samples(self):
        fill = Mock()
        fill.vae.dtype = torch.bfloat16
        fill.vae.config.shift_factor = 0.0
        fill.vae.config.scaling_factor = 1.0
        fill.vae.encode.return_value.latent_dist.sample.return_value = torch.ones(1, 1, 2, 2)
        fill._pack_latents.return_value = torch.ones(1, 1, 4)
        mask_tokens = torch.zeros(1, 1, 4, dtype=torch.bfloat16)
        fill.prepare_mask_latents.return_value = (mask_tokens, mask_tokens)
        fill.transformer.config.guidance_embeds = False
        prediction = torch.zeros(1, 1, 4, requires_grad=True)
        transformer = Mock(return_value=(prediction,))
        canvas = torch.zeros(1, 3, 16, 16, dtype=torch.uint8)
        prompt = torch.zeros(1, 1, 8, dtype=torch.bfloat16)
        with (
            patch.object(torch, "randn_like", side_effect=torch.zeros_like),
            patch.object(torch, "randn", side_effect=torch.zeros),
        ):
            loss = editing_loss(transformer, fill, canvas, canvas[:, :1], prompt, prompt[:, 0])
        hidden = transformer.call_args.kwargs["hidden_states"]
        self.assertEqual(hidden.dtype, torch.bfloat16)
        torch.testing.assert_close(hidden[:, :, :4], torch.full_like(mask_tokens, 0.5))
        self.assertEqual(loss.item(), 1.0)
        loss.backward()
        self.assertTrue(prediction.grad.isfinite().all())

    def test_cuda_check_uses_assigned_rank_before_loading_weights(self):
        acc = Mock(device=torch.device("cuda:1"), num_processes=2, process_index=1)
        ready = torch.tensor(1, dtype=torch.int32)
        with (
            patch.object(torch.cuda, "device") as device,
            patch.object(torch.cuda, "get_device_name", return_value="test"),
            patch.object(torch.cuda, "is_bf16_supported") as bf16,
            patch.object(torch, "ones", return_value=ready) as allocate,
            patch("builtins.print"),
        ):
            def check_bound_device():
                device.return_value.__enter__.assert_called()
                return True

            bf16.side_effect = check_bound_device
            acc.reduce.return_value = torch.tensor(2, dtype=torch.int32)
            check_cuda_workers(acc)
            device.assert_called_once_with(acc.device)
            allocate.assert_called_once_with((), dtype=torch.int32, device=acc.device)
            acc.reduce.assert_called_once_with(ready, reduction="sum")
            acc.reduce.return_value = ready
            with self.assertRaisesRegex(RuntimeError, "reached 1 of 2"):
                check_cuda_workers(acc)

        acc.device = torch.device("cpu")
        with self.assertRaisesRegex(RuntimeError, "rank 1 is on cpu"):
            check_cuda_workers(acc)

    def test_edges_and_single_pixels(self):
        for shape in ((10, 17), (17, 10), (1, 1)):
            for point in ((0, 0), (-1, -1), None):
                mask = np.zeros(shape, dtype=np.uint8)
                if point is None:
                    mask[-10:, -10:] = 1
                else:
                    mask[point] = 1
                for box_fn in (_bounds, _target_box):
                    y1, y2, x1, x2 = box_fn(mask)
                    self.assertEqual(mask[y1:y2, x1:x2].sum(), mask.sum())

    def test_pairs_need_only_four_directories_and_match_relative_paths(self):
        with TemporaryDirectory() as temp:
            roots = [Path(temp) / name for name in ("set-a", "set=b")]
            for root in roots:
                for part in PARTS:
                    directory = root / part / "scene"
                    directory.mkdir(parents=True)
                    if part.endswith("mask"):
                        mask = np.zeros((45, 67), dtype=np.uint8)
                        mask[39:, 61:] = 255
                        Image.fromarray(mask).save(directory / "frame.png")
                    else:
                        Image.new("RGB", (67, 45), (50, 150, 20)).save(directory / "frame.jpg")
            data = EditDataset(roots, 32)
            self.assertEqual(len(data), 2)
            self.assertEqual(set(data[0]), {"reference", "mask", "canvas"})
            self.assertEqual(tuple(data[0]["canvas"].shape), (3, 32, 64))
            masks = []
            for i in range(3):
                np.random.seed(42)
                masks.append(canvas_mask(data[0]["mask"].unsqueeze(0), "anneal", i, 3))
            self.assertGreater(masks[0].sum().item(), 0)
            self.assertTrue(torch.all(masks[0] <= masks[1]) and torch.all(masks[1] <= masks[2]))
            self.assertFalse(masks[-1][..., :32].any())
            (roots[0] / "tar_image/scene/frame.jpg").unlink()
            with self.assertRaisesRegex(ValueError, "Expected one image"):
                EditDataset(roots, 32)

    def test_empty_pairs_are_filtered_before_batches_are_drawn(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for part in PARTS:
                (root / part).mkdir()
                for name in ("valid.png", "bad-ref.png", "bad-target.png"):
                    empty = (part, name) in {("ref_mask", "bad-ref.png"), ("tar_mask", "bad-target.png")}
                    Image.new("L", (20, 25), 0 if empty else 255).save(root / part / name)
            dataset = EditDataset([root], 32)
            skipped = dataset.filter_empty_masks()
            self.assertCountEqual(skipped, [root / "ref_mask/bad-ref.png", root / "tar_mask/bad-target.png"])
            self.assertEqual(len(dataset), 1)
            self.assertEqual(dataset.samples[0][1].name, "valid.png")
            self.assertTrue(all(path.is_file() for path in skipped))
            Image.new("L", (20, 25), 0).save(root / "ref_mask/valid.png")
            with self.assertRaisesRegex(ValueError, "Every training pair"):
                dataset.filter_empty_masks()

    def test_paper_mask_schedule_and_seeded_contours(self):
        self.assertEqual(Counter(annealed_mask_mode(i, 6000) for i in range(6000)),
                         {"fine": 3000, "rough": 1500, "box": 1500})
        panel = torch.zeros(1, 256, 256, dtype=torch.uint8)
        panel[0, 0, 0] = 1
        panel[0, 60:200, 80:120] = 1
        panel[0, 160:200, 120:180] = 1
        np.random.seed(7)
        rough = canvas_mask(panel, "anneal", 3000, 6000)
        np.random.seed(7)
        box = canvas_mask(panel, "anneal", 4500, 6000)
        np.random.seed(19)
        other = canvas_mask(panel, "rough", 0, 1)
        self.assertFalse(torch.equal(rough, other))
        self.assertFalse(rough[..., :256].any())
        mask = rough[0, 0, :, 256:]
        self.assertTrue(torch.all(mask >= panel[0]))
        yy, xx = torch.where(mask > 0)
        expected_box = torch.zeros_like(mask)
        expected_box[yy.min():yy.max() + 1, xx.min():xx.max() + 1] = 1
        torch.testing.assert_close(box[0, 0, :, 256:], expected_box)

    def test_tiny_target_survives_downsampling(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            Image.new("RGB", (1024, 1024), (50, 150, 20)).save(root / "image.png")
            mask = np.zeros((1024, 1024), dtype=np.uint8)
            mask[511, 511] = 255
            Image.fromarray(mask).save(root / "mask.png")
            item = prepare_inputs(root / "image.png", root / "mask.png",
                                  root / "image.png", root / "mask.png", 16)
            self.assertIsNotNone(item.mask.crop((16, 0, 32, 16)).getbbox())
            self.assertIsNone(item.mask.crop((0, 0, 16, 16)).getbbox())

    def test_shuffled_pairs_are_sharded_and_reshuffled_each_epoch(self):
        dataset = range(20)
        ranks = [training_batches(dataset, 2, 0, 7, rank, 2) for rank in (0, 1)]
        serial = training_batches(dataset, 4, 0, 7, 0, 1)
        epochs = []
        for _ in range(2):
            order = []
            for _ in range(5):
                combined = torch.stack([next(rank) for rank in ranks], dim=1).flatten()
                torch.testing.assert_close(combined, next(serial))
                order.extend(combined.tolist())
            self.assertCountEqual(order, dataset)
            epochs.append(order)
        self.assertNotEqual(*epochs)

    def test_anchor_and_best_assistant_remain_active_per_reference(self):
        logits = torch.tensor([[4., 2., 1., 3., 0.], [1., 2., 0., 3., 1.], [0., 0., 0., 0., 0.]])
        weights = anchor_weights(logits)
        self.assertEqual(weights.gt(0).int().tolist(), [[1, 0, 0, 1, 0], [1, 1, 0, 1, 0], [1, 1, 0, 0, 0]])
        torch.testing.assert_close(weights.sum(dim=1), torch.ones(3))
        torch.testing.assert_close(weights[1, [0, 1, 3]], logits[1, [0, 1, 3]].softmax(dim=0))

    def test_editing_loss_trains_both_router_and_experts_and_round_trips(self):
        torch.manual_seed(17)
        model = nn.Module()
        model.x_embedder = nn.Linear(3, 2, bias=False)
        layers = attach_experts(model)
        layer = layers["x_embedder"]
        inputs = torch.randn(3, 4, 3)
        target = torch.randn(3, 4, 2)
        features = torch.randn(3, 4096)
        layer.reference_features = features
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        # The zero-initialized up projections receive gradients on the first update.
        # Once their edits differ, the same objective also supplies a routing gradient.
        for step in range(2):
            optimizer.zero_grad()
            (layer(inputs) - target).square().mean().backward()
            self.assertGreater(layer.b.grad.norm().item(), 0)
            if step:
                self.assertGreater(layer.a.grad.norm().item(), 0)
                self.assertGreater(layer.router.expert_head.weight.grad.norm().item(), 0)
                self.assertGreater(layer.router.scalar_head.weight.grad.norm().item(), 0)
            self.assertIsNone(layer.base.weight.grad)
            optimizer.step()
        with TemporaryDirectory() as temp:
            root = Path(temp)
            experts = save_joint_experts(layers, root)
            with safe_open(str(experts), framework="pt") as packed:
                self.assertEqual(packed.metadata()["routing"], ANCHOR_GUIDED)
                self.assertEqual(packed.metadata()["branch_order"], ",".join(BRANCHES))
                self.assertTrue(torch.equal(packed.get_tensor("transformer.x_embedder.lora_B.weight"), layer.b.bfloat16()))
            router_path = save_router(layers, root)
            with safe_open(str(router_path), framework="pt") as stored:
                self.assertEqual(stored.metadata()["routing"], ANCHOR_GUIDED)
            inference = nn.Module()
            inference.x_embedder = nn.Linear(3, 2, bias=False)
            inference.x_embedder.load_state_dict(layer.base.state_dict())
            routed = install_routers(inference, root)
            with torch.no_grad():
                # Match the BF16 checkpoint precision before comparing the two entry points.
                for param in (layer.a, layer.b, *layer.router.parameters()):
                    param.copy_(param.bfloat16())
                expected = layer(inputs)
                expected_weights = anchor_weights(layer.router.logits(features))
                for index in range(len(features)):
                    select_routes(routed, features[index:index+1, None])
                    for slot, weight in routed[0].mixture:
                        self.assertAlmostEqual(weight, expected_weights[index, slot].item(), places=5)
                    torch.testing.assert_close(inference.x_embedder(inputs[index:index+1]), expected[index:index+1])

    def test_checkpoint_validation_precedes_backbone_changes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = nn.Module()
            model.x_embedder = nn.Linear(2, 3)
            original = model.x_embedder
            parameters = {"transformer.x_embedder.lora_A.weight": torch.zeros(5, RANK, 2),
                          "transformer.x_embedder.lora_B.weight": torch.zeros(5, 3, RANK)}
            router = Router()
            save_file({"x_embedder." + key: value for key, value in router.state_dict().items()},
                      str(root / "router.safetensors"))
            path = root / "experts.safetensors"
            save_file(parameters, str(path), metadata={"branch_order": ",".join(reversed(BRANCHES))})
            with self.assertRaisesRegex(ValueError, "routing order"):
                install_routers(model, root)
            parameters["transformer.x_embedder.lora_B.weight"] = torch.zeros(4, 3, RANK)
            save_file(parameters, str(path), metadata={"branch_order": ",".join(BRANCHES)})
            with self.assertRaisesRegex(ValueError, "packed dimensions"):
                install_routers(model, root)
            parameters["transformer.x_embedder.lora_B.weight"] = torch.zeros(5, 3, RANK)
            save_file(parameters, str(path), metadata={"branch_order": ",".join(BRANCHES), "routing": ANCHOR_GUIDED})
            with self.assertRaisesRegex(ValueError, "routing rule"):
                install_routers(model, root)
            self.assertIs(model.x_embedder, original)

    def test_earlier_checkpoint_loads_for_inference_and_router_training(self):
        original = Router().state_dict()
        stored = {"x_embedder." + key.replace("scalar", "v1"): tensor for key, tensor in original.items()}
        earlier_order = ",".join(("v1", *BRANCHES[1:]))
        with TemporaryDirectory() as temp:
            root = Path(temp)
            router_path = root / "router.safetensors"
            save_file(stored, str(router_path), metadata={"format": "pt"})
            a, b = torch.randn(5, RANK, 3), torch.randn(5, 2, RANK)
            save_file({"transformer.x_embedder.lora_A.weight": a, "transformer.x_embedder.lora_B.weight": b},
                      str(root / "experts.safetensors"), metadata={"branch_order": earlier_order})
            model = nn.Module()
            model.x_embedder = nn.Linear(3, 2)
            routed, = install_routers(model, root)
            training_model = nn.Module()
            training_model.x_embedder = nn.Linear(3, 2)
            training_layers = attach_experts(training_model)
            initialize_routers(training_layers, router_path)
            warmed = training_layers["x_embedder"].router
            for layer in (routed.router, warmed):
                torch.testing.assert_close(layer.state_dict(), original)
            x = torch.randn(1, 4, 3)
            with torch.no_grad():
                for param in routed.router.parameters():
                    param.zero_()
                for slot in range(len(BRANCHES)):
                    routed.router.scalar_head.bias.fill_(int(slot == 0))
                    routed.router.expert_head.bias.zero_()
                    if slot:
                        routed.router.expert_head.bias[slot - 1] = 1
                    select_routes([routed], torch.zeros(1, 1, 4096))
                    self.assertEqual(routed.active, slot)
                    expected = routed.base(x) + (x @ a[slot].T) @ b[slot].T
                    torch.testing.assert_close(routed(x), expected)


if __name__ == "__main__":
    unittest.main()
