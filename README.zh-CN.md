# A²-Edit · 参考图像引导的局部编辑

[English](README.md)

<p align="center">
  <a href="https://huggingface.co/zhenghuayu/ASqureEdit"><img src="assets/buttons/hugging-face.png" width="98" height="34" alt="Hugging Face 模型权重"></a>
  <a href="https://huayu-zheng.github.io/a2edit-project-page/assets/paper/A_Square_Edit.pdf"><img src="assets/buttons/paper.png" width="78" height="34" alt="ECCV 2026 论文"></a>
  <a href="https://huayu-zheng.github.io/a2edit-project-page/"><img src="assets/buttons/project-page.png" width="68" height="34" alt="项目主页"></a>
</p>

[![A²-Edit 论文中的参考图引导编辑和多步编辑示例](assets/teaser.webp)](https://huayu-zheng.github.io/a2edit-project-page/assets/figures/teaser.png)

## 环境配置

在包含 `train.py` 和 `inference.py` 的目录运行以下命令。默认配置使用 Python 3.10 和支持 bfloat16 的 NVIDIA GPU。

```bash
conda create -n a2edit python=3.10 -y
conda activate a2edit
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

使用发布权重推理时，从上方的 Hugging Face 模型仓库下载 `router.safetensors` 和 `experts.safetensors`，放进与仓库同级的 `ASquareEdit-weights/` 目录。若使用其他目录，在推理命令后加上 `--weights-dir /path/to/weights`。

首次从 Hugging Face 加载基础模型时，先在两个模型页获取访问权限，再运行 `huggingface-cli login`。若已下载基础模型，可用 `--fill-model` 和 `--redux-model` 分别指定本地 Diffusers 目录。[FLUX.1-Fill-dev](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev) · [FLUX.1-Redux-dev](https://huggingface.co/black-forest-labs/FLUX.1-Redux-dev)

## 推理

准备参考图、目标图和两张黑白掩码。参考掩码用白色标出要提取的物体，目标掩码用白色标出要编辑的位置，其余区域填黑。每张掩码与对应图片的尺寸一致。在仓库目录下运行，将示例文件名换成自己的路径。

```bash
python inference.py --reference ref.jpg --reference-mask ref-mask.png --target target.jpg --target-mask target-mask.png
```

结果默认保存为 `result.png`，尺寸与目标图一致。可用 `--output outputs/edit.png` 指定输出路径。运行 `python inference.py --help` 可查看全部参数。

## 联合训练

每个训练样本包含参考图、参考掩码、编辑后的目标真值图和目标掩码。将同一样本的四个文件放在各自目录下的相同位置，文件名相同，扩展名可以不同。每张掩码的尺寸应与对应图像一致。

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

训练时，路由器根据参考图为 LoRA 专家分配权重。路由器和专家通过同一个编辑损失联合学习，FLUX Fill 主干保持冻结。默认掩码策略依次使用精细掩码、粗掩码和外接矩形。

输出目录须为新目录或空目录。训练完成后，目录中会生成 `experts.safetensors` 和 `router.safetensors`。推理时传入 `--weights-dir runs/weights` 即可使用。如需从已有权重初始化路由器，可在训练命令中加上 `--init-router /path/to/router.safetensors`。

双卡训练时，将 `python train.py` 换为 `torchrun --standalone --nproc-per-node=2 train.py`。用 `python train.py --help` 查看训练参数，用 `python -m unittest discover -s tests -v` 运行测试。

A²-Edit 自有代码按 MIT 许可证发布，图像预处理代码保留原作者声明。[许可证](LICENSE) · [预处理代码声明](LICENSES/image-preprocessing-MIT.txt)
