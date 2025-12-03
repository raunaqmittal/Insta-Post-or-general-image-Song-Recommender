# Insta-Post-or-general-image-Song-Recommender

> **📥 Download Trained Model:** [Click here to download the trained ResNet50 model]([YOUR_GOOGLE_DRIVE_LINK_HERE](https://drive.google.com/file/d/1lXP6Pbvfa8l1XnFNk7IEq-WwTqAEDfet/view?usp=sharing))  
> Extract and place the `.pth` files in the `checkpoints/` folder before running the notebook.

---

## 📌 Project Overview

An AI-powered system that analyzes images (Instagram posts, selfies, scenes) and recommends songs that match the mood and context of the image.

## 🎯 Features

- **Scene Classification**: Identifies 36 scene categories using fine-tuned ResNet50
- **Person Detection**: Uses YOLOv8n to detect people in images
- **Emotion Recognition**: Analyzes facial emotions using DeepFace
- **Mood-Based Song Recommendation**: Matches image mood to 225K+ songs from Spotify dataset
- **Fast Inference**: 2.63s total processing time per image

## 🏗️ Architecture

1. **Scene Detection**: ResNet50 (transfer learning from Places365) → 36 Instagram scene categories
2. **Person Detection**: YOLOv8n → COCO person class detection
3. **Emotion Analysis**: DeepFace → 7 emotion categories
4. **Mood Mapping**: Scene + Emotion → 6D mood vector (valence, energy, danceability, acousticness, instrumentalness, speechiness)
5. **Song Matching**: Euclidean distance over vectorized Spotify features

## 📊 Model Performance

- **Test Accuracy**: 91.77%
- **Training Accuracy**: 99.59%
- **Validation Accuracy**: 88.67%
- **94.4% of classes** have accuracy ≥70%
- **Dataset**: 2,736 images (2,160 train, 288 val, 288 test)

## 🎨 Scene Categories (36 Total)

**Original 21 Categories**: bedroom_chill, cafe_sitting, concert_crowd, couple_photo, festival, gym_selfie, house_party_casual, jamming, mirror_selfie, mountain_hiking, nature_alone, nightlife_casual, person_with_car, restaurant_dining, rooftop_hangout, selfie_indoor, selfie_outdoor, sunset_golden_hour, urban_street_style, wedding_celebration, group_photo_friends

**New 15 Categories**: abandoned_house_dark, action_car_chase_scene, action_hand_to_hand_fight, action_shootout_cinematic, beach_person, birthday_party, crime_scene, emotional_window_rain, flooded_street_disaster, foggy_graveyard_night, futuristic_lab_glow, haunted_corridor, misty_bridge_early_morning, mountains_starry_sky, post_apocalyptic_city, rainy_street_noir, wildfire_forest_glow

## 🛠️ Tech Stack

- **Deep Learning**: PyTorch 2.6, torchvision
- **Models**: ResNet50 (Places365 pretrained), YOLOv8n, DeepFace
- **Data Processing**: NumPy, pandas, scikit-learn
- **Hardware**: CUDA 11.8, RTX 3050 Ti (4GB VRAM)

## 📁 Project Structure

```
├── Song_Recommender.ipynb          # Main pipeline notebook
├── checkpoints/                     # Model weights (download separately)
│   ├── confusion_matrix_test.png
│   ├── training_analysis.png
│   └── training_history.json
├── data/
│   ├── emotion_adjustment.csv       # Emotion-to-mood mapping
│   ├── scene_mood_mapping.csv       # Scene-to-mood mapping
│   └── songs_metadata.csv           # 225K+ Spotify songs
├── requirements.txt                 # Python dependencies
└── environment.yml                  # Conda environment
```

## 🚀 Setup Instructions

### 1. Clone Repository

```bash
git clone https://github.com/raunaqmittal/Insta-Post-or-general-image-Song-Recommender.git
cd Insta-Post-or-general-image-Song-Recommender
```

### 2. Download Model Weights

Download the trained model from [Google Drive](YOUR_GOOGLE_DRIVE_LINK_HERE) and place the `.pth` files in the `checkpoints/` folder.

### 3. Install Dependencies

```bash
# Using conda (recommended)
conda env create -f environment.yml
conda activate ml-project

# Or using pip
pip install -r requirements.txt
```

### 4. Run the Notebook

```bash
jupyter notebook Song_Recommender.ipynb
```

## 💡 Usage Example

```python
# Load image
image_path = "path/to/your/image.jpg"

# Get song recommendation
recommended_songs = recommend_song_for_image(image_path, top_k=5)
```

## 📈 Training Details

- **Optimizer**: Adam (lr=0.0001)
- **Scheduler**: ReduceLROnPlateau
- **Epochs**: 35 (early stopping at 27)
- **Batch Size**: 16
- **Data Augmentation**: RandomCrop, HorizontalFlip, ColorJitter, Rotation, Grayscale
- **Best Model**: Epoch 20 (highest test accuracy)

## 🎵 Song Database

- **Size**: 225,457 tracks
- **Features**: Spotify audio features (valence, energy, danceability, acousticness, instrumentalness, speechiness)
- **Distance Metric**: Euclidean distance for song matching

## 📊 Results Visualization

Training curves, confusion matrix, and per-class accuracy plots are available in the `checkpoints/` folder.

## 🔧 Future Improvements

- Larger dataset (500+ images per category)
- Vision Transformer models
- Model quantization for faster inference
- Mobile deployment (ONNX export)

## 📄 License

This project is open-source and available under the MIT License.

## 👤 Author

**Raunaq Mittal**

- GitHub: [@raunaqmittal](https://github.com/raunaqmittal)

## 🙏 Acknowledgments

- Places365 dataset for pretrained ResNet50 weights
- Spotify for audio features dataset
- YOLOv8 by Ultralytics
- DeepFace library for emotion recognition
