# MNIST Image Classifier

A simple image classification program that recognizes handwritten digits (0-9) using a neural network.

## What This Does

This program loads the MNIST dataset, trains a neural network to recognize handwritten digits, and makes predictions on test images. It shows the results visually so you can see how well the model is working.

## Requirements

You'll need Python 3.7 or higher and these packages:
- NumPy (for numerical operations)
- Matplotlib (for displaying images)
- TensorFlow (for the neural network)
- OpenCV (optional, for extra image processing)

## Installation

Install all the required packages:

```bash
pip install numpy matplotlib tensorflow opencv-python
```

Or if you prefer using the requirements file:

```bash
pip install -r requirements.txt
```

## How to Run

Just run this command:

```bash
python mnist_classifier.py
```

The program will:
1. Load the MNIST dataset (downloads automatically on first run)
2. Normalize the images and prepare the labels
3. Build a simple neural network
4. Train for 5 epochs (takes about 2-3 minutes)
5. Test the model and show accuracy
6. Make predictions on sample images and display them

## What to Expect

When you run the program, you'll see output like this:

```
Loading MNIST dataset...
Training set: 60000 images
Test set: 10000 images

Building neural network model...
Training the model...

Epoch 1/5
...
Epoch 5/5

Test Accuracy: 97.50%

Making predictions on 5 sample images...
```

## Output Files

The program creates these files:
- `predictions.png` - Shows predictions on multiple test images
- `single_prediction.png` - Detailed view of one prediction

## How the Code Works

**Data Loading**
The program loads 60,000 training images and 10,000 test images from MNIST. Each image is 28x28 pixels.

**Preprocessing**
- Normalizes pixel values from 0-255 to 0-1
- Converts labels to one-hot encoding (e.g., digit 5 becomes [0,0,0,0,0,1,0,0,0,0])

**Model Structure**
- Flatten layer: Converts 28x28 image into 784 numbers
- Hidden layer: 128 neurons with ReLU activation
- Output layer: 10 neurons with softmax (one per digit)

**Training**
- Uses Adam optimizer
- 5 epochs with 10% validation split
- Batch size of 128

**Predictions**
The program makes predictions on test images and shows the results with confidence scores.

## Model Performance

Expected accuracy: 96-98% on test data

## Customization

Want to change something? Here are some options:

**Train for more epochs:**
In `train_model()`, change:
```python
epochs=5  # Change to 10 for better accuracy
```

**See more predictions:**
In `main()`, change:
```python
predict_sample_images(model, x_test, y_test, num_samples=5)  # Change 5 to any number
```

**Test a specific image:**
In `main()`, change:
```python
predict_single_image(model, x_test, y_test, image_index=0)  # Change index 0-9999
```

## Troubleshooting

**TensorFlow won't install?**
Try: `pip install tensorflow==2.13.0`

**Module not found error?**
Run: `pip install --upgrade numpy matplotlib tensorflow opencv-python`

**Out of memory?**
In `train_model()`, reduce batch size to 64

## Project Files

```
interview/
├── mnist_classifier.py      # Main program
├── README.md                 # This file
├── requirements.txt          # Dependencies
├── EXPLANATION.md            # Project explanation
├── predictions.png           # Generated output
└── single_prediction.png     # Generated output
```
