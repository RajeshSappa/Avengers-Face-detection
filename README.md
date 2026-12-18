# 🦸 Avengers Face Detection Using Transfer Learning

## 📌 Project Overview

This project implements an Avengers character face classification system using **Deep Learning and Transfer Learning**.

The objective is to identify and classify Avengers characters from input images using a pre-trained ResNet50 model.

Instead of training a CNN from scratch, this project uses a pre-trained ResNet50 architecture with ImageNet weights. The original classification layer is replaced with custom fully connected layers to classify five Avengers characters.

The model is implemented using PyTorch and Torchvision, with GPU acceleration through Google Colab.

## 🎯 Project Objectives

- Build an image classification model using Transfer Learning.
- Understand and implement a pre-trained ResNet50 architecture.
- Apply image preprocessing and data augmentation.
- Train a custom classification head for Avengers character recognition.
- Predict character names from uploaded images.
- Display prediction confidence scores.

## 👥 Characters Classified

The model classifies images into the following five categories:

1. Chris Evans (Captain America)
2. Chris Hemsworth (Thor)
3. Mark Ruffalo (Hulk)
4. Robert Downey Jr. (Iron Man)
5. Scarlett Johansson (Black Widow)

## 🗂️ Dataset Information

The dataset is organized into training and validation directories using the PyTorch `ImageFolder` format.

| Dataset | Number of Images |
|---|---:|
| Training | 274 |
| Validation | 120 |
| Total | 394 |

### Dataset Structure

```text
Avengers/
│
├── train/
│   ├── chris_evans/
│   ├── chris_hemsworth/
│   ├── mark_ruffalo/
│   ├── robert_downey_jr/
│   └── scarlett_johansson/
│
└── Validation/
    ├── chris_evans/
    ├── chris_hemsworth/
    ├── mark_ruffalo/
    ├── robert_downey_jr/
    └── scarlett_johansson/
```

## 🧠 Model Architecture

### Transfer Learning – ResNet50

ResNet50 is a deep Convolutional Neural Network (CNN) architecture that uses residual connections to improve the training of deep neural networks.

In this project:

- A pre-trained ResNet50 model is loaded with ImageNet weights.
- The existing model parameters are frozen.
- The original fully connected classification layer is replaced.
- A custom classification head is added to predict five Avengers characters.

### Custom Classification Head

```text
Pre-trained ResNet50
        |
        v
Feature Extraction (2048)
        |
        v
Linear Layer (2048 → 128)
        |
        v
Batch Normalization
        |
        v
ReLU Activation
        |
        v
Linear Layer (128 → 5)
        |
        v
Predicted Avengers Character
```

## ⚙️ Image Preprocessing

All input images are resized to 224 × 224 pixels.

### Training Transformations

- Resize images to 224 × 224.
- Random affine transformation.
- Random horizontal flipping.
- Convert images into tensors.
- Normalize using ImageNet mean and standard deviation.

### Validation Transformations

- Resize images to 224 × 224.
- Convert images into tensors.
- Apply ImageNet normalization.

**Normalization values:**

```python
mean = [0.485, 0.456, 0.406]
std  = [0.229, 0.224, 0.225]
```

## 🔧 Technologies and Libraries

| Technology | Purpose |
|---|---|
| Python | Programming language |
| PyTorch | Deep Learning framework |
| Torchvision | Pre-trained models and image transformations |
| ResNet50 | Transfer Learning architecture |
| NumPy | Numerical operations |
| Pandas | Data handling |
| Matplotlib | Visualization |
| PIL | Image processing |
| Google Colab | Model training environment |

## 🚀 Model Training Configuration

| Parameter | Value |
|---|---|
| Pre-trained Model | ResNet50 |
| Input Image Size | 224 × 224 |
| Batch Size | 16 |
| Number of Classes | 5 |
| Epochs | 5 |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Loss Function | CrossEntropyLoss |
| Learning Rate Scheduler | StepLR |
| Step Size | 4 |
| Gamma | 0.1 |
| Device | CUDA GPU (when available) |

## 📊 Model Performance

The model was trained for five epochs, and its training and validation performance was recorded.

| Epoch | Training Accuracy | Validation Accuracy |
|---|---:|---:|
| 1 | 90.88% | 95.00% |
| 2 | 93.43% | 96.67% |
| 3 | 92.70% | 97.50% |
| 4 | 93.43% | 98.33% |
| 5 | 92.34% | 100.00% |

**Best Recorded Validation Accuracy: 100%**

Note: These are the results recorded in the notebook. They represent performance on the validation dataset and do not establish generalization to unseen real-world images.

## 🔍 Image Prediction

The trained model supports predictions on newly uploaded images.

The prediction pipeline:

1. Upload one or more images.
2. Convert images into RGB format.
3. Apply the validation preprocessing transformations.
4. Pass the images through the trained ResNet50 model.
5. Apply Softmax to calculate class probabilities.
6. Identify the predicted character using the highest probability.
7. Display the predicted character and confidence score.

### Prediction Output

The notebook displays:

- Input image
- Predicted Avengers character
- Prediction confidence percentage

## 💻 Installation and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/RajeshSappa/Avengers-Face-detection.git
```

### 2. Navigate to the Project Directory

```bash
cd Avengers-Face-detection
```

### 3. Install Dependencies

```bash
pip install torch torchvision numpy pandas matplotlib pillow
```

### 4. Open the Notebook

Open `Avengers_transferlearning.ipynb` using Google Colab or Jupyter Notebook.

### 5. Prepare the Dataset

Upload the `Avengers.zip` dataset to Google Drive and ensure the notebook's dataset paths match your folder structure.

### 6. Execute the Notebook

Run the notebook cells sequentially to:

- Load and preprocess the dataset.
- Initialize the pre-trained ResNet50 model.
- Train the custom classification head.
- Evaluate training and validation performance.
- Upload images and generate predictions.

## 📚 Key Learnings

- Understanding CNN and ResNet50 architectures.
- Practical implementation of Transfer Learning using PyTorch.
- Working with pre-trained ImageNet models.
- Freezing model parameters for feature extraction.
- Designing custom fully connected classification layers.
- Image preprocessing and data augmentation.
- Model training, validation, and performance evaluation.
- Making predictions using Softmax probabilities.

## 🔮 Future Improvements

- Increase the size and diversity of the training dataset.
- Experiment with fine-tuning selected ResNet50 layers.
- Compare ResNet50 with VGG16, EfficientNet, and MobileNet.
- Improve model generalization using additional data augmentation.
- Deploy the trained model using Streamlit or Flask.

## 👨‍💻 Author

**Rajesh Sappa**

GitHub: [RajeshSappa](https://github.com/RajeshSappa)

Project Repository: [Avengers Face Detection](https://github.com/RajeshSappa/Avengers-Face-detection)

---

⭐ If you find this project useful, consider giving the repository a star!
