# Image Classifier — CIFAR-10 CNN

A Convolutional Neural Network (CNN) built with PyTorch to classify images into 10 categories: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, and truck.

## Tech Stack
- Python, PyTorch, torchvision
- CIFAR-10 dataset (60,000 images)
- CNN with 3 conv layers + dropout regularization

## Results
- Test Accuracy: ~75-80% after 20 epochs

## How to Run
```bash
pip install -r requirements.txt
python train.py
python predict.py your_image.jpg
```

## What I Learned
- Building CNN architectures from scratch
- Training loops, backpropagation, and optimization
- Evaluating model performance with accuracy and loss curves