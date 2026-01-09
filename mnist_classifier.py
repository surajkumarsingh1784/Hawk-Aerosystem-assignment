"""
MNIST Image Classification Program
A simple AI-based image classifier using TensorFlow/Keras
"""

import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.utils import to_categorical


def load_and_preprocess_data():
    """
    Load MNIST dataset and preprocess images and labels
    
    Returns:
        Preprocessed training and testing data
    """
    print("Loading MNIST dataset...")
    # Load dataset (60,000 training images, 10,000 test images)
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    
    print(f"Training set: {x_train.shape[0]} images")
    print(f"Test set: {x_test.shape[0]} images")
    print(f"Image size: {x_train.shape[1]}x{x_train.shape[2]}")
    
    # Normalize pixel values from 0-255 to 0-1
    x_train = x_train / 255.0
    x_test = x_test / 255.0
    
    # Convert labels to one-hot encoding
    # Example: 5 becomes [0, 0, 0, 0, 0, 1, 0, 0, 0, 0]
    y_train = to_categorical(y_train, 10)
    y_test = to_categorical(y_test, 10)
    
    print("Data preprocessing completed!\n")
    return x_train, y_train, x_test, y_test


def build_model():
    """
    Build a simple neural network for image classification
    
    Returns:
        Compiled Keras model
    """
    print("Building neural network model...")
    
    model = Sequential([
        # Flatten layer: Convert 28x28 image to 784-element vector
        Flatten(input_shape=(28, 28)),
        
        # Hidden layer: 128 neurons with ReLU activation
        Dense(128, activation='relu'),
        
        # Output layer: 10 neurons (one for each digit 0-9) with softmax
        Dense(10, activation='softmax')
    ])
    
    # Compile model with optimizer, loss function, and metrics
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("Model architecture:")
    model.summary()
    print()
    
    return model


def train_model(model, x_train, y_train):
    """
    Train the neural network model
    
    Args:
        model: Keras model to train
        x_train: Training images
        y_train: Training labels
    
    Returns:
        Training history
    """
    print("Training the model...")
    print("This may take a few minutes...\n")
    
    history = model.fit(
        x_train, y_train,
        epochs=5,
        batch_size=128,
        validation_split=0.1,
        verbose=1
    )
    
    print("\nTraining completed!")
    return history


def evaluate_model(model, x_test, y_test):
    """
    Evaluate model performance on test data
    
    Args:
        model: Trained Keras model
        x_test: Test images
        y_test: Test labels
    """
    print("\nEvaluating model on test data...")
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test Accuracy: {test_accuracy * 100:.2f}%")
    print(f"Test Loss: {test_loss:.4f}\n")


def predict_sample_images(model, x_test, y_test, num_samples=5):
    """
    Make predictions on sample images and display results
    
    Args:
        model: Trained Keras model
        x_test: Test images
        y_test: Test labels (one-hot encoded)
        num_samples: Number of sample images to predict
    """
    print(f"Making predictions on {num_samples} sample images...\n")
    
    # Create figure with subplots
    fig, axes = plt.subplots(1, num_samples, figsize=(15, 3))
    
    for i in range(num_samples):
        # Get random sample
        idx = np.random.randint(0, len(x_test))
        sample_image = x_test[idx]
        true_label = np.argmax(y_test[idx])
        
        # Prepare image for prediction (add batch dimension)
        sample_input = np.expand_dims(sample_image, axis=0)
        
        # Make prediction
        prediction = model.predict(sample_input, verbose=0)
        predicted_class = np.argmax(prediction)
        confidence = np.max(prediction) * 100
        
        # Display image with prediction
        axes[i].imshow(sample_image, cmap='gray')
        axes[i].axis('off')
        
        # Color code: green if correct, red if wrong
        color = 'green' if predicted_class == true_label else 'red'
        axes[i].set_title(
            f'Pred: {predicted_class}\nTrue: {true_label}\n({confidence:.1f}%)',
            color=color,
            fontsize=10
        )
        
        print(f"Image {i+1}: Predicted = {predicted_class}, "
              f"Actual = {true_label}, "
              f"Confidence = {confidence:.2f}%")
    
    plt.tight_layout()
    plt.savefig('predictions.png', dpi=150, bbox_inches='tight')
    print("\nPrediction results saved as 'predictions.png'")
    plt.show()


def predict_single_image(model, x_test, y_test, image_index=0):
    """
    Make prediction on a single image with detailed output
    
    Args:
        model: Trained Keras model
        x_test: Test images
        y_test: Test labels
        image_index: Index of image to predict
    """
    print(f"\n{'='*50}")
    print("SINGLE IMAGE PREDICTION")
    print(f"{'='*50}")
    
    sample_image = x_test[image_index]
    true_label = np.argmax(y_test[image_index])
    
    # Display the image
    plt.figure(figsize=(4, 4))
    plt.imshow(sample_image, cmap='gray')
    plt.axis('off')
    plt.title(f'Test Image (True Label: {true_label})', fontsize=12)
    plt.savefig('single_prediction.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # Prepare for prediction
    sample_input = np.expand_dims(sample_image, axis=0)
    
    # Get prediction probabilities
    prediction = model.predict(sample_input, verbose=0)
    predicted_class = np.argmax(prediction)
    
    print(f"\nTrue Label: {true_label}")
    print(f"Predicted Digit: {predicted_class}")
    print(f"\nPrediction Probabilities for each digit:")
    print("-" * 40)
    
    for digit in range(10):
        prob = prediction[0][digit] * 100
        bar = '█' * int(prob / 2)
        print(f"Digit {digit}: {prob:5.2f}% {bar}")
    
    print(f"\n{'='*50}")
    
    if predicted_class == true_label:
        print("✓ Prediction is CORRECT!")
    else:
        print("✗ Prediction is INCORRECT!")
    
    print(f"{'='*50}\n")


def main():
    """
    Main function to run the complete image classification pipeline
    """
    print("\n" + "="*60)
    print("MNIST HANDWRITTEN DIGIT CLASSIFICATION")
    print("AI-Based Image Processing Program")
    print("="*60 + "\n")
    
    # Step 1: Load and preprocess data
    x_train, y_train, x_test, y_test = load_and_preprocess_data()
    
    # Step 2: Build the neural network model
    model = build_model()
    
    # Step 3: Train the model
    history = train_model(model, x_train, y_train)
    
    # Step 4: Evaluate the model
    evaluate_model(model, x_test, y_test)
    
    # Step 5: Make predictions on sample images
    predict_sample_images(model, x_test, y_test, num_samples=5)
    
    # Step 6: Detailed prediction on single image
    predict_single_image(model, x_test, y_test, image_index=0)
    
    print("="*60)
    print("Program completed successfully!")
    print("="*60)


if __name__ == "__main__":
    main()
