import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
# from mediapipe.framework.formats import landmark_pb2
import time
import webbrowser

# mp_hands = mp.solutions.hands
# mp_drawing = mp.solutions.drawing_utils
# mp_drawing_styles = mp.solutions.drawing_styles

DETECTION_RESULT = None
url=["https://www.instagram.com/","https://www.facebook.com/","https://www.youtube.com/","https://www.youtube.com/watch?v=n61ULEU7CO0&list=RDn61ULEU7CO0&start_radio=1","https://www.linkedin.com/","https://www.twitter.com/","https://www.reddit.com/","https://chat.openai.com/","https://www.github.com/"]
f=0
fl=0
def save_result(result: vision.HandLandmarkerResult, unused_output_image: mp.Image, timestamp_ms: int):
    global DETECTION_RESULT
    DETECTION_RESULT = result

def count_fingers(hand_landmarks, handedness):
    tips_ids = [8, 12, 16, 20]
    fingers = []

    # Thumb
    thumb_open = hand_landmarks[4].x > hand_landmarks[3].x if handedness == "Left" else hand_landmarks[4].x < hand_landmarks[3].x
    fingers.append(0 if thumb_open else 1)
        
    # Other 4 fingers
    for tip_id in tips_ids:
        if hand_landmarks[tip_id].y < hand_landmarks[tip_id - 2].y:
            fingers.append(1)
        else:
            fingers.append(0)

    return sum(fingers)

cap = cv2.VideoCapture(0)

base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.LIVE_STREAM,
    num_hands=1,
    result_callback=save_result)

with vision.HandLandmarker.create_from_options(options) as detector:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        detector.detect_async(mp_image, int(time.time() * 1000))

        finger_count = 0

        if DETECTION_RESULT and DETECTION_RESULT.hand_landmarks:
            hand_landmarks = DETECTION_RESULT.hand_landmarks[0]
            handedness = DETECTION_RESULT.handedness[0][0].category_name
            finger_count = count_fingers(hand_landmarks, handedness)

            # Draw landmarks
            # hand_landmarks_proto = landmark_pb2.NormalizedLandmarkList()
            # hand_landmarks_proto.landmark.extend([
            #     landmark_pb2.NormalizedLandmark(x=landmark.x, y=landmark.y, z=landmark.z) for landmark in hand_landmarks
            # ])
            # mp_drawing.draw_landmarks(
            #     frame,
            #     hand_landmarks_proto,
            #     mp_hands.HAND_CONNECTIONS,
            #     mp_drawing_styles.get_default_hand_landmarks_style(),
            #     mp_drawing_styles.get_default_hand_connections_style())
            if finger_count == 0:
                fl=1
            if (not(hand_landmarks[4].x > hand_landmarks[3].x if handedness == "Left" else hand_landmarks[4].x < hand_landmarks[3].x)) and fl==1:
                f+=1
                fl=0
            if finger_count == 5:
                f=0
            if finger_count == 2 and f>2 and f<url.__len__()+2:
                webbrowser.open(url[f-3])
                f=0

        cv2.putText(frame, f'PROGRAM: {f}', (50, 100),
                    cv2.FONT_ITALIC, 2, (0, 255, 0), 3)

        cv2.imshow("Finger Counter", frame)



        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()

cap.release()
cv2.destroyAllWindows()