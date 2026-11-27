import os
import cv2
import json
import argparse
import kagglehub
import mediapipe as mp
from tqdm import tqdm

def normalize_landmarks(landmarks):
    if not landmarks:
        return None
    
    # Base is wrist (0)
    base_x = landmarks[0].x
    base_y = landmarks[0].y
    base_z = landmarks[0].z

    # Calculate bounding box or hand span to normalize scale
    min_x = min([lm.x for lm in landmarks])
    max_x = max([lm.x for lm in landmarks])
    min_y = min([lm.y for lm in landmarks])
    max_y = max([lm.y for lm in landmarks])
    
    scale = max(max_x - min_x, max_y - min_y, 0.001)
    
    normalized = []
    for lm in landmarks:
        normalized.extend([
            (lm.x - base_x) / scale,
            (lm.y - base_y) / scale,
            (lm.z - base_z) / scale
        ])
        
    return normalized

def main():
    parser = argparse.ArgumentParser(description="Extract MediaPipe landmarks from Kaggle ASL Alphabet Dataset")
    parser.add_argument("--limit", type=int, default=100, help="Number of images to process per class (default: 100)")
    args = parser.parse_args()

    print("Downloading dataset from Kaggle...")
    dataset_path = kagglehub.dataset_download("grassknoted/asl-alphabet")
    
    # The dataset has subdirectories: asl_alphabet_train/asl_alphabet_train and asl_alphabet_test/asl_alphabet_test
    train_dir = os.path.join(dataset_path, "asl_alphabet_train", "asl_alphabet_train")
    if not os.path.exists(train_dir):
        # Depending on how kagglehub unpacks it, it might just be the top level
        train_dir = os.path.join(dataset_path, "asl_alphabet_train")
        if not os.path.exists(train_dir):
            print(f"Could not find training directory in {dataset_path}")
            return
            
    print(f"Dataset path: {train_dir}")
    
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=0.5
    )
    
    classes = sorted(os.listdir(train_dir))
    dataset_records = []
    
    print(f"Processing up to {args.limit} images per class...")
    for label in tqdm(classes, desc="Classes"):
        class_dir = os.path.join(train_dir, label)
        if not os.path.isdir(class_dir):
            continue
            
        images = os.listdir(class_dir)
        processed_count = 0
        
        for img_name in images:
            if processed_count >= args.limit:
                break
                
            img_path = os.path.join(class_dir, img_name)
            image = cv2.imread(img_path)
            if image is None:
                continue
                
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = hands.process(image_rgb)
            
            if results.multi_hand_landmarks:
                # We only take the first hand detected
                landmarks = results.multi_hand_landmarks[0].landmark
                normalized = normalize_landmarks(landmarks)
                
                if normalized and len(normalized) == 63:
                    dataset_records.append({
                        "label": label,
                        "landmarks": normalized
                    })
                    processed_count += 1
                    
    hands.close()
    
    output_file = 'dataset_landmarks.json'
    with open(output_file, 'w') as f:
        json.dump(dataset_records, f)
        
    print(f"Extracted {len(dataset_records)} total landmarks.")
    print(f"Saved to {output_file}")

if __name__ == '__main__':
    main()
