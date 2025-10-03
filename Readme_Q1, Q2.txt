Q1: Vision Transformer (ViT) on CIFAR-10

This project implements a Vision Transformer (ViT) trained on CIFAR-10 using PyTorch. The goal is to classify 10 classes of images with high accuracy.

How to run in Colab

Open a new Colab notebook.

Set Runtime → GPU.

Copy the training code cell (ViT implementation + training loop) and run.

After training, run the visualization cell to see confusion matrix, misclassified images, and optionally loss/accuracy curves.

Config for Best Model
Parameter	Value
Image Size	32
Patch Size	4
Input Channels	3
Num Classes	10
Embedding Dim	384
Depth (Blocks)	12
Num Heads	6
MLP Ratio	4.0
Dropout	0.0
Attention Dropout	0.0
Batch Size	128
Learning Rate	3e-4
Weight Decay	0.05
Warmup Epochs	5
Epochs	60
Results
Metric	Value
Best Validation Accuracy	84.14%
Test Accuracy	84.14%
Analysis / Observations

Patch size: 4×4 worked well for 32×32 images. Smaller patches could improve performance but increase computation.

Depth vs Width: Increasing depth (more transformer blocks) gave better accuracy; embedding dim 384 balanced performance and memory.

Augmentations: Random cropping and horizontal flip helped generalization.

Optimizer & LR Schedule: AdamW with cosine scheduler and warmup stabilized training.

Misclassifications: Confusion matrix and sample misclassified images show CIFAR-10 classes like cat vs dog are harder to separate.

Bonus: Non-overlapping patches performed well; overlapping patches might further improve performance at cost of complexity.





Q2: Text-Driven Image Segmentation with SAM 2

This repository demonstrates a **text-prompted image segmentation pipeline** using [GroundingDINO](https://huggingface.co/IDEA-Research/grounding-dino-base) for object localization and [SAM 2](https://huggingface.co/meta/sam-2-hiera-base-plus) for segmentation, fully compatible with Google Colab.



Pipeline Overview

1. **Installation and Setup**
    - All required dependencies (`transformers`, `torch`, `Pillow`, `timm`, `einops`) are installed programmatically.
    - The device (GPU if available, otherwise CPU) is detected and used automatically.

2. **Model Loading**
    - Loads GroundingDINO (for text-to-bounding-box) and SAM 2 (for segmentation mask) from Hugging Face.

3. **User Input**
    - The image is loaded from a URL (can be easily modified to upload your own image).
    - The user supplies a text prompt describing the object to segment.

4. **Text-to-Box (GroundingDINO)**
    - GroundingDINO predicts bounding boxes for objects matching the text prompt.
    - The box with the highest score is selected (if any).

5. **Segmentation (SAM 2)**
    - The selected bounding box is used as a prompt for SAM 2, which predicts a pixel-perfect segmentation mask.

6. **Visualization**
    - The original image with the predicted box, and the image overlaid with the segmentation mask, are displayed side-by-side.


## 🛠️ How to Run (Colab/Notebook)

1. run Q2.ipynb 
2. The script will install dependencies, load models, and process the test image and prompt.
3. To use your own image or prompt, simply change `Config.IMAGE_URL` or `Config.TEXT_PROMPT` at the top.



References

- [GroundingDINO: Marrying DINO with grounding capability](https://github.com/IDEA-Research/GroundingDINO)
- [SAM 2: Segment Anything Model 2](https://huggingface.co/meta/sam-2-hiera-base-plus)
- [Hugging Face Transformers Documentation](https://huggingface.co/docs/transformers/main/en/index)
