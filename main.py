import cv2
import mediapipe as mp
import numpy as np
mp_drawing=mp.solutions.drawing_utils
mp_pose=mp.solutions.pose
pose = mp_pose.Pose()
counter=0
stage=None

def CalculateAngle(cshoulder,celbow,cwrist):
    cshoulder=np.array(cshoulder)
    celbow=np.array(celbow)
    cwrist=np.array(cwrist)
    a = np.array(cshoulder)
    b = np.array(celbow)
    c = np.array(cwrist)

    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    if angle > 180.0:
        angle = 360 - angle
    return angle

cap=cv2.VideoCapture(0)
while True:
    ret,frame=cap.read()
    if not ret:
        break
    imgRGB=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
    results=pose.process(imgRGB)
    if results.pose_landmarks:
        mp_drawing.draw_landmarks(frame,results.pose_landmarks,mp_pose.POSE_CONNECTIONS)
        for id,lm in enumerate(results.pose_landmarks.landmark):
            h,w,c=frame.shape
            print(id,lm)
        landmarks=results.pose_landmarks.landmark
        cshoulder=[int(landmarks[11].x*w),int(landmarks[11].y*h)]
        celbow = [int(landmarks[13].x * w), int(landmarks[13].y * h)]
        cwrist = [int(landmarks[15].x * w), int(landmarks[15].y * h)]

        angle=CalculateAngle(cshoulder,celbow,cwrist)
        cv2.putText(frame,str(int(angle)),tuple(celbow),cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
        if angle>160:
            stage="down"
        if angle < 50 and stage == 'down':
            stage = "up"
            counter += 1
            print("Reps:", counter)
        cv2.rectangle(frame, (0, 0), (150, 70), (0, 0, 0), -1)
        cv2.putText(frame, f'Reps: {counter}', (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2, cv2.LINE_AA)

    cv2.imshow("Gym Tracker",frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

