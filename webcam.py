import cv2
import numpy as np
from tensorflow.keras.models import load_model
import mediapipe as mp
import os

# Load model with error handling
model_file = "model.h5"
if os.path.exists(model_file):
    model = load_model(model_file)
    print(f"Model loaded from {model_file}")
else:
    print(f"Error: Model file '{model_file}' not found!")
    print(f"Current directory: {os.getcwd()}")
    exit()

# Initialize Mediapipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1)
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Toggle for drawing landmarks
show_landmarks = False

cap = cv2.VideoCapture(0)
print("Starting webcam.")
print("Press 'q' to exit")
print("Press 'l' to toggle face landmarks")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break
    
    h, w, c = frame.shape
    
    # Convert to RGB for Mediapipe
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)
    
    # Draw face landmarks if toggle is on
    if show_landmarks and results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            # Draw landmarks as circles
            for landmark in face_landmarks.landmark:
                x = int(landmark.x * w)
                y = int(landmark.y * h)
                cv2.circle(frame, (x, y), 2, (0, 255, 0), 1)
            
            # Draw face contour lines
            contour_indices = [
                10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
                397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
                172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109, 10
            ]
            
            contour_points = []
            for idx in contour_indices:
                if idx < len(face_landmarks.landmark):
                    landmark = face_landmarks.landmark[idx]
                    x = int(landmark.x * w)
                    y = int(landmark.y * h)
                    contour_points.append([x, y])
            
            if contour_points:
                contour_points = np.array(contour_points, dtype=np.int32)
                cv2.polylines(frame, [contour_points], False, (0, 255, 0), 2)
    
    # Convert to grayscale and resize to 64x64 for prediction
    img_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    img = cv2.resize(img_gray, (64, 64))
    img = img / 255.0
    img = img.reshape(1, 64, 64, 1)

    if results.multi_face_landmarks:
        pred = model.predict(img, verbose=0)[0][0]
        confidence = 1 - pred if pred < 0.5 else pred
        label = "Non-Fatigued" if pred < 0.5 else "Fatigued"
    else:
        label = "No Face"
        confidence = 0.0

    # Display result with color coding
    color = (0, 255, 0) if label == "Non-Fatigued" else (0, 0, 255) if label == "Fatigued" else (0, 165, 255)
    cv2.putText(frame, f"{label} ({confidence:.2f})", (20, 40), cv2.FONT_HERSHEY_SIMPLEX,  
                1, color, 2)
    
    # Display mode indicator
    mode_text = "Landmarks: ON" if show_landmarks else "Landmarks: OFF"
    cv2.putText(frame, mode_text, (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 
                0.7, (255, 255, 255), 1)

    cv2.imshow("Fatigue Detection - Press 'L' for Landmarks, 'Q' to Exit", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == ord('Q'):
        print("Exiting...")
        break
    elif key == ord('l') or key == ord('L'):
        show_landmarks = not show_landmarks
        status = "ON" if show_landmarks else "OFF"
        print(f"Landmarks toggled {status}")

print("Closing webcam...")
cap.release()
cv2.destroyAllWindows()
print("Done!")