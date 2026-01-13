# Art Classifier CNN

iOS art classification app using ResNet50 CNN - recognizes 7 famous artists with 100% validation accuracy.

## Features

- 7 Artists Recognition: Altro, Chagall, Klimt, Monet, Picasso, Renoir, Van Gogh
- 100% Validation Accuracy
- Real-time camera + photo library support
- CoreML integration

## Architecture

- Backbone: ResNet50
- Training: 10 hours, 13 epochs with early stopping
- Preprocessing: ImageNet normalization + RGB correction

## Project Structure

- convert_FINAL_WORKING.py
- train_cleaned_model.py
- training_history_cleaned.png

## Bugs Fixed

1. Dropout Layer - Kept in eval mode
2. Softmax Missing - Added wrapper
3. RGB Inversion - Fixed BGRA to RGB

## Results

- Validation Accuracy: 100%
- Training Time: 10 hours

## Author

LC150358 - January 2026