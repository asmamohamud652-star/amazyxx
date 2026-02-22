import cv2
import os
from ultralytics import YOLO

# 1. Setup
model = YOLO('yolov8n.pt') 
ROOT_FOLDER = r"Real time Accident"

# Lists of folders based on their content type
IMAGE_FOLDERS = ["train", "Image"]
VIDEO_FOLDERS = ["car", "car-test"]

def process_image(path, name):
    results = model(path)
    annotated = results[0].plot()
    cv2.putText(annotated, f"IMG: {name}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.imshow("Full System Scan", annotated)
    cv2.waitKey(500) # Show for half a second

def process_video(path, name):
    cap = cv2.VideoCapture(path)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        results = model(frame, conf=0.25)
        annotated = results[0].plot()
        cv2.putText(annotated, f"VIDEO: {name}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        cv2.imshow("Full System Scan", annotated)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()

# 2. Main Logic: Scan Everything
def run_all():
    print("🚀 Starting Global Scan of all Folders...")
    
    # Loop through the subfolders
    for subfolder in os.listdir(ROOT_FOLDER):
        sub_path = os.path.join(ROOT_FOLDER, subfolder)
        
        if not os.path.isdir(sub_path):
            continue

        # Go deeper into 'accident' and 'non-accident' folders
        for category in ["accident", "non-accident"]:
            category_path = os.path.join(sub_path, category)
            
            if os.path.exists(category_path):
                print(f"📂 Scanning: {subfolder} -> {category}")
                
                for filename in os.listdir(category_path):
                    file_full_path = os.path.join(category_path, filename)
                    
                    # Connection Logic: Decide if it's a Video or Image
                    if subfolder in IMAGE_FOLDERS:
                        process_image(file_full_path, filename)
                    elif subfolder in VIDEO_FOLDERS:
                        process_video(file_full_path, filename)

    cv2.destroyAllWindows()
    print("✅ All folders (train, Image, car, car-test) processed!")

if __name__ == "__main__":
    run_all()