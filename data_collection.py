import cv2
import os

# Create folders if not exist
os.makedirs('data/with_mask', exist_ok=True)
os.makedirs('data/without_mask', exist_ok=True)

# Initialize webcam
cam = cv2.VideoCapture(0)
face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Choose label
label = input("Enter 'with' for mask or 'without' for no mask: ").strip().lower()
save_path = 'data/with_mask' if label == 'with' else 'data/without_mask'

count = 0
print("Press ESC to stop manually or wait until 100 images are captured.")

while True:
    ret, frame = cam.read()
    if not ret:
        print("❌ Failed to grab frame.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = frame[y:y+h, x:x+w]
        count += 1
        filename = f"{save_path}/{label}_{count}.jpg"
        cv2.imwrite(filename, face)
        
        # ✅ Show count in terminal
        print(f"Captured {count} images", end='\r')

        # Draw rectangle
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

    # Display camera
    cv2.imshow("Data Collection", frame)

    # Stop with ESC or after 100 images
    if cv2.waitKey(1) == 27 or count >= 100:
        print("\n✅ Data collection finished.")
        break

# Release resources
cam.release()
cv2.destroyAllWindows()
