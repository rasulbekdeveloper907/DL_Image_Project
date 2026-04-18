# Image Classification Beginner Project

This project is a complete beginner-friendly deep learning pipeline for binary image classification using PyTorch, torchvision, and OpenCV.

The project teaches the full workflow:

1. find and download data
2. organize folders
3. labeling by folder names
4. dataset loading
5. transforms
6. normalization
7. resizing
8. batching
9. DataLoader
10. CNN model
11. training
12. evaluation
13. save model
14. load model and predict on a new image

The default dataset is a small subset of CIFAR-10 with only 2 classes:

- `dog`
- `frog`

If the CIFAR-10 download fails, the project falls back to a small synthetic dataset so the pipeline can still run end to end for learning purposes.

## Project Structure

```text
image_dl_project/
│
├── data/
│   ├── raw/
│   ├── train/
│   ├── val/
│   └── test/
│
├── outputs/
│   ├── models/
│   ├── plots/
│   └── predictions/
│
├── src/
│   ├── download_data.py
│   ├── prepare_data.py
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── utils.py
│
├── requirements.txt
└── README.md
```

## How The Data Is Downloaded

- `src/download_data.py` downloads CIFAR-10 using `torchvision.datasets.CIFAR10`
- it keeps only class `0 = dog` and class `1 = frog`
- it saves all selected images into `data/raw/all/dog/` and `data/raw/all/frog/`
- OpenCV is used to write images to disk
- if the public download fails, the script creates a fallback dataset using `torchvision.datasets.FakeData`

## How Folder Labels Work

This project uses folder names as labels:

- `data/train/dog/` means label `dog`
- `data/train/frog/` means label `frog`

Because the folder structure is clear, `torchvision.datasets.ImageFolder` can automatically assign labels.

## Preprocessing Pipeline

Training transforms:

- resize to `128 x 128`
- random horizontal flip
- small random rotation
- convert to tensor
- normalize with mean `(0.5, 0.5, 0.5)` and std `(0.5, 0.5, 0.5)`

Validation and test transforms:

- resize to `128 x 128`
- convert to tensor
- normalize

## Model

The model is a simple CNN from scratch:

- Conv -> ReLU -> MaxPool
- Conv -> ReLU -> MaxPool
- Flatten -> Linear -> ReLU -> Linear

It is intentionally small and CPU-friendly.

## What Each Script Does

- `src/download_data.py`
  Downloads or creates the raw dataset.

- `src/prepare_data.py`
  Splits raw images into `train`, `val`, and `test` folders.

- `src/dataset.py`
  Builds transforms, datasets, and DataLoaders.

- `src/model.py`
  Defines the small CNN model.

- `src/train.py`
  Trains the model, prints loss and accuracy, saves the best model, and saves training plots.

- `src/evaluate.py`
  Evaluates the trained model on the test set and saves a confusion matrix.

- `src/predict.py`
  Loads the trained model and predicts one new image.

- `src/utils.py`
  Contains helper functions for paths, plotting, JSON saving, and reproducibility.

## Installation

Open a terminal inside `image_dl_project/` and run:

```bash
pip install -r requirements.txt
```

## Exact Command Order To Run The Full Project

Run the project in this exact order:

```bash
cd image_dl_project
python src/download_data.py
python src/prepare_data.py
python src/train.py --epochs 5 --batch_size 16
python src/evaluate.py
python src/predict.py
```

`predict.py` will automatically use the first image it finds in the test folder.

If you want to choose your own image, run:

```bash
python src/predict.py --image_path data/test/airplane/some_image.png
```

You can choose a real image from:

- `data/test/dog/`
- `data/test/frog/`

## Training Outputs

After training, the project saves:

- model weights to `outputs/models/best_cnn_model.pth`
- class names to `outputs/models/class_names.json`
- training history to `outputs/plots/training_history.json`
- training curves to `outputs/plots/training_curves.png`
- confusion matrix to `outputs/plots/confusion_matrix.png`
- prediction images to `outputs/predictions/`

## Notes For CPU Users

- this project runs on CPU only
- batch size is kept small
- image size is moderate at `128 x 128`
- the CNN is intentionally simple
- default epochs are small so beginners can finish training faster

## Teaching Flow Connection

The scripts connect in this order:

1. `download_data.py` creates the raw image collection
2. `prepare_data.py` organizes the images into labeled folders
3. `dataset.py` reads folders and applies transforms
4. `model.py` defines the CNN
5. `train.py` trains and saves the best model
6. `evaluate.py` checks performance on test data
7. `predict.py` loads the model and predicts one new image
