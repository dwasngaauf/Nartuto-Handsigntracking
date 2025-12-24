import cv2
import mediapipe as mp
import pandas as pd

handSigns = ["bird", "horse", "tiger"]
numberofFrame = 300

mpHands = mp.solutions.hands
hands = mpHands.Hands(max_num_hands=2, min_detection_confidence=0.7)
mpDraw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Unable to open webcam!")

def makeLandmarkTimestep(results):
    c_lm = []
    if results.multi_hand_landmarks and len(results.multi_hand_landmarks) == 2:
        for hand_landmarks in results.multi_hand_landmarks:
            for lm in hand_landmarks.landmark:
                c_lm.extend([lm.x, lm.y, lm.z])
    else:
        c_lm = None
    return c_lm

def drawLandmarkonImage(mpDraw, results, img):
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mpDraw.draw_landmarks(img, hand_landmarks, mpHands.HAND_CONNECTIONS)
    return img

for label in handSigns:
    print(f"\ncollect datasets for: {label}")
    lm_list = []
    count = 0
    input("press enter to start collecting data ...")
    
    # Đếm ngược chuẩn bị
    for i in range(10, 0, -1):
        ret, frame = cap.read()
        if not ret:
            continue
        cv2.putText(frame, f"Start colleting {label} in {i}s...", (50, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
        cv2.imshow("dwasngaauf", frame)
        cv2.waitKey(1000)
    
    print("Start collecting data!")
    
    temp_frame_count = count
    
    while count < numberofFrame:
        ret, frame = cap.read()
        if not ret:
            continue
        
        frameRGB = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frameRGB)
        
        lm = makeLandmarkTimestep(results)
        
        if lm is not None:
            lm_list.append(lm)
            count += 1
            temp_frame_count = count
            
            frame = drawLandmarkonImage(mpDraw, results, frame)
            cv2.putText(frame, f"{label} | Frame: {count}/{numberofFrame}", (10,30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        else:
            cv2.putText(frame, f"Waiting to notice 2 hands | Frame: {temp_frame_count}/{numberofFrame}", 
                       (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
        
        cv2.imshow("dwasngaauf", frame)
        
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break
    
    # Lưu dữ liệu
    df = pd.DataFrame(lm_list)
    df.to_csv(f"data/{label}.txt", index=False, header=False)
    print(f"done collecting data for {label} - Has collected {count} frames")

hands.close()       
cap.release()
cv2.destroyAllWindows()
print("complete collecting data.")