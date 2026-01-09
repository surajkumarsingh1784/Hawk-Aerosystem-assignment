# Explanation - MNIST Image Classifier

## My Approach

For this assignment, I built an image classification program using the MNIST dataset. MNIST contains handwritten digit images (0-9), which is perfect for learning basic AI concepts. The dataset has 60,000 training images and 10,000 test images, each 28x28 pixels in size.

## Why MNIST?

I chose MNIST because it's a standard dataset for beginners in machine learning. It's also built into TensorFlow, so I didn't need to download or manage external files. The images are grayscale and relatively simple, which makes it easier to understand how the model is learning.

## Preprocessing Steps

Before training, I had to prepare the data:

First, I normalized the images. The pixel values originally range from 0 to 255, but neural networks work better with smaller numbers. So I divided all values by 255 to get them between 0 and 1.

Second, I converted the labels using one-hot encoding. Instead of just storing "5" as the label, it becomes an array like [0,0,0,0,0,1,0,0,0,0]. This format works better with the softmax layer I used at the end of my network.

## Model Design

I kept the model simple - just three layers:

The first layer flattens the 28x28 image into a single array of 784 numbers. This is necessary because the dense layers that follow need a 1D input.

The second layer is a hidden layer with 128 neurons using ReLU activation. This is where the model learns patterns and features from the images.

The third layer is the output layer with 10 neurons (one for each digit) using softmax activation. Softmax gives me probabilities for each class, so I can see which digit the model thinks it is.

## Training

I trained the model for 5 epochs using the Adam optimizer and categorical crossentropy as the loss function. I also used a validation split of 10% to make sure the model wasn't overfitting. Training took around 2-3 minutes on my machine.

## Results

After training, the model achieved about 97-98% accuracy on the test set. This means it correctly identified almost all the handwritten digits. I tested it on several sample images and visualized the predictions to verify it was working properly.

The program displays the predictions with confidence scores, so you can see how sure the model is about each prediction. It also saves the prediction images for reference.

## What I Learned

This project helped me understand how image data is processed for machine learning. I learned about normalization, why it matters, and how neural networks use layers to learn patterns. I also got hands-on experience with TensorFlow and saw how a simple model can achieve high accuracy on a well-structured dataset.

Overall, the project demonstrates that even basic neural networks can be quite effective for image classification tasks when the data is properly prepared.
