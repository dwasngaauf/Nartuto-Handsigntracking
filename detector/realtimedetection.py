import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf

label = "Initializing..."
n_time_steps = 10 
lm_list = []

# MediaPipe Hands
mpHands = mp.solutions.hands
hands = mpHands.Hands(
    static_image_mode=False,
    max_num_hands=2, 
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)
mpDraw = mp.solutions.drawing_utils

# Load model
print("Loading model...")
model = tf.keras.models.load_model("hand_sign_model.h5")
print("Model loaded!")

labels = ["bird", "horse", "tiger"]  # bird=0, horse=1, tiger=2

cap = cv2.VideoCapture(0)

def make_landmark_timestep(results):
    c_lm = []
    if results.multi_hand_landmarks and len(results.multi_hand_landmarks) == 2:
        for hand_landmarks in results.multi_hand_landmarks:
            for lm in hand_landmarks.landmark:
                c_lm.extend([lm.x, lm.y, lm.z])
        return c_lm
    return None

def draw_landmark_on_image(mpDraw, results, img):
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mpDraw.draw_landmarks(
                img, 
                hand_landmarks, 
                mpHands.HAND_CONNECTIONS,
                mpDraw.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                mpDraw.DrawingSpec(color=(255, 0, 0), thickness=2)
            )
    return img

def detect(model, lm_list):
    global label

    lm_list = np.array(lm_list)  # Shape: (10, 168)
    lm_list = np.expand_dims(lm_list, axis=0)  # Shape: (1, 10, 168)
    
    print(f"Input shape: {lm_list.shape}")
    
    predictions = model.predict(lm_list, verbose=0)
    predicted_class = np.argmax(predictions[0])
    confidence = np.max(predictions[0])
    
    print(f"Predictions: {predictions[0]}")
    print(f"Predicted: {labels[predicted_class]} ({confidence:.2f})")
    
    if confidence > 0.6:
        label = f"{labels[predicted_class]} ({confidence:.2f})"
    else:
        label = f"Low confidence: {labels[predicted_class]} ({confidence:.2f})"
    
    return label

# Main loop
print("🎥 Starting tracking...")
print("Hand signs: bird, horse, tiger")
print("Need 10 frames to be able to predict hand signs")
print("⌨️ Press 'q' to quit")

while True:
    success, img = cap.read()
    if not success:
        break
    
    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)
    
    if results.multi_hand_landmarks:
        c_lm = make_landmark_timestep(results)
        
        if c_lm is not None:
            lm_list.append(c_lm)
            
            current_count = len(lm_list)
            info_text = f"Frames: {current_count}/{n_time_steps}"
            cv2.putText(img, info_text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            if current_count == n_time_steps:
                try:
                    detect(model, lm_list)
                    lm_list = [] 
                    cv2.putText(img, "RESET! Collecting new sequence...", (10, 60), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                except Exception as e:
                    print(f"❌ Error while predicting: {e}")
                    label = "Prediction error"
                    lm_list = []
        else:
            current_count = len(lm_list)
            cv2.putText(img, f"Need 2 hands | Current: {current_count}/{n_time_steps}", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    else:
        current_count = len(lm_list)
        cv2.putText(img, f"No hands | Current: {current_count}/{n_time_steps}", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    
    img = draw_landmark_on_image(mpDraw, results, img)
    
    cv2.putText(img, label, (10, img.shape[0] - 10), 
               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    cv2.imshow("Hand Sign Detection - Press Q to quit", img)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Dattebayo!")