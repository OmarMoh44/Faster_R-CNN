# Faster R-CNN on PASCAL VOC 2007

PyTorch implementation of Faster R-CNN (Ren et al., 2015) using a VGG-16 backbone initialized from ImageNet weights.
This project implements the detector components directly (RPN, RoI head, box utilities, VOC evaluation) without using torchvision detection APIs.

## What This Project Contains

- VGG-16 feature extractor (stride 16 output feature map)
- Region Proposal Network (anchor generation, objectness + box regression)
- Detection head (RoI pooling + classification/regression)
- 4-step alternating training pipeline
- VOC 2007 loader with resize + normalization + optional horizontal flip
- VOC-style mAP evaluation at IoU 0.5 and per-class AP chart
- Standalone single-image inference script

## Project Structure

```
Faster_R-CNN/
├── inference.py                 # Single-image inference entry point
├── makefile                     # Convenience targets for train/infer
├── faster_rcnn_VOCtrain.ipynb   # Notebook workflow (training/inference experiments)
├── voc_faster_rcnn_final.pth    # Example trained weights
├── data/
│   ├── __init__.py
│   └── voc_dataset.py           # VOC dataset parsing + preprocessing
├── model/
│   ├── anchors.py               # Anchor generation utilities
│   ├── backbone.py              # VGG-16 backbone (ImageNet-pretrained option)
│   ├── detection_head.py        # RoI head + detector losses
│   ├── faster_rcnn.py           # End-to-end model wrapper
│   └── rpn.py                   # RPN forward pass + RPN losses
├── train/
│   ├── learning.py              # Iteration-based train loops and checkpoint resume
│   ├── pipeline.py              # End-to-end 4-step train + evaluate runner
│   └── steps.py                 # Step1..Step4 alternating training logic
└── utils/
    ├── __init.py
    ├── box_utils.py             # IoU, bbox transforms, clipping, NMS
    └── eval.py                  # VOC AP/mAP computation
```

## Requirements

Install the core dependencies:

```bash
pip install torch torchvision numpy pillow matplotlib tqdm
```

## Dataset Setup (VOC 2007)

Download and extract VOC trainval and test archives into the same root folder.

Expected directory layout:

```text
<DATA_PATH>/
├── VOCtrainval_06-Nov-2007/
│   └── VOCdevkit/
│       └── VOC2007/
└── VOCtest_06-Nov-2007/
    └── VOCdevkit/
    └── VOC2007/
```

## Training

The main training entry point is:

```bash
python -m train.pipeline --data-path <DATA_PATH> --checkpoint-path checkpoints
```

Default iteration schedule:

- Step 1 (RPN): 60k warm + 20k cool
- Step 2 (Detector): 60k warm + 20k cool
- Step 3 (RPN fine-tune with shared conv): 20k warm + 10k cool
- Step 4 (Detector fine-tune with fixed shared conv + RPN): 20k warm + 10k cool

You can override iteration counts:

```bash
python -m train.pipeline \
    --data-path <DATA_PATH> \
    --checkpoint-path checkpoints \
    --iter-warm 2000 --iter-cool 500 \
    --iter-ft-warm 500 --iter-ft-cool 200
```

Using makefile shortcuts:

```bash
make train DATA_PATH=<DATA_PATH> CHECKPOINT_PATH=checkpoints
```

## Outputs

Training saves:

- Step checkpoints: step1_rpn.pth, step2_detector.pth, step3_rpn_shared.pth
- Final model: faster_rcnn_final.pth
- Evaluation chart: final_chart.png

Intermediate mid-iteration checkpoints are created for resume support and automatically cleaned after each step completes.

## Inference

Run on one image:

```bash
python inference.py \
    --image-path <IMAGE_PATH> \
    --model-path checkpoints/faster_rcnn_final.pth \
    --score-thresh 0.5
```

Or through makefile:

```bash
make infer IMAGE_PATH=<IMAGE_PATH> MODEL_PATH=checkpoints/faster_rcnn_final.pth SCORE_THRESH=0.5
```

The script prints detected class, confidence, and bounding box coordinates in original image scale.

## Download the trained model weights

| Model | File | Source |
| ----- | -------------- | ------ |
| Faster R-CNN | `faster_rcnn_final.pth` | [HuggingFace](https://huggingface.co/OmarMoh11/faster-RCNN/resolve/main/experiments/model_10/faster_rcnn_final.pth) |

## Notes

- Backbone initialization uses torchvision VGG-16 ImageNet weights by default during training.
- Inference loads weights from the provided checkpoint path and runs on CUDA if available, otherwise CPU.
