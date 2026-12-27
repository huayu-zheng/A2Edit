# A²-Edit · Reference-Guided Local Image Editing

[CN](README.zh-CN.md "简体中文")

<p align="center">
  <a href="https://huggingface.co/zhenghuayu/ASqureEdit"><img src="assets/buttons/hugging-face.png" width="98" height="34" alt="Hugging Face model weights"></a>
  <a href="https://huayu-zheng.github.io/a2edit-project-page/assets/paper/A_Square_Edit.pdf"><img src="assets/buttons/paper-en.png" width="52" height="34" alt="ECCV 2026 paper"></a>
  <a href="https://huayu-zheng.github.io/a2edit-project-page/"><img src="assets/buttons/project-page-en.png" width="92" height="34" alt="Project page"></a>
</p>

[![Reference-guided and multi-step edits from the A²-Edit paper.](assets/teaser.webp)](https://huayu-zheng.github.io/a2edit-project-page/assets/figures/teaser.png)

## Environment setup

Run the following commands from the directory containing `train.py` and `inference.py`. The default configuration uses Python 3.10 and an NVIDIA GPU with bfloat16 support.

```bash
conda create -n a2edit python=3.10 -y
conda activate a2edit
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

For inference with the released model, download `router.safetensors` and `experts.safetensors` using the Hugging Face button above. Place both files in `../ASquareEdit-weights/`, relative to the repository root. To load them from another directory, add `--weights-dir /path/to/weights` to the inference command.

Request access to both FLUX base models on their Hugging Face pages. Once you have access, run `huggingface-cli login` before the first download. If you already have local copies in Diffusers format, pass the Fill directory with `--fill-model` and the Redux directory with `--redux-model`. [FLUX.1-Fill-dev](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev) · [FLUX.1-Redux-dev](https://huggingface.co/black-forest-labs/FLUX.1-Redux-dev)

## Inference

Prepare a reference image, a target image, and a black-and-white mask for each. Each mask must match the dimensions of its image. In the reference mask, mark the object to transfer in white. In the target mask, mark the region to edit in white. Use black everywhere else.

Run the command from the repository root, replacing the example filenames with your own paths.

```bash
python inference.py --reference ref.jpg --reference-mask ref-mask.png --target target.jpg --target-mask target-mask.png
```

The script saves `result.png` at the same width and height as the target image. To choose a different output path, add `--output outputs/edit.png`. Run `python inference.py --help` to see all options.

## Joint training

Each training pair consists of a reference image, its mask, the ground-truth edited target, and the target mask. Use the same relative path and filename stem across the four directories. Images and masks may have different extensions. Each mask must match the dimensions of its image.

```text
data/pairs/
  ref_image/001.jpg
  ref_mask/001.png
  tar_image/001.jpg
  tar_mask/001.png
```

```bash
python train.py --data data/pairs --output-dir runs/weights \
  --steps 1000 --batch-size 1 --accumulate 4
```

The router uses the reference image to weight the LoRA experts. Both learn from the editing loss while the FLUX Fill backbone stays frozen. The default mask schedule progresses from precise masks to rough masks and bounding boxes.

Choose a new or empty output directory. Training saves `experts.safetensors` and `router.safetensors` there. Pass `--weights-dir runs/weights` to the inference command to use them. To initialize the router from a checkpoint, add `--init-router /path/to/router.safetensors` to the training command.

For two GPUs, replace `python train.py` with `torchrun --standalone --nproc-per-node=2 train.py`. Use `python train.py --help` for training options or `python -m unittest discover -s tests -v` to run the tests.

The A²-Edit source is distributed under the MIT license. The image preprocessing code includes its original attribution. [License](LICENSE) · [Preprocessing attribution](LICENSES/image-preprocessing-MIT.txt)
