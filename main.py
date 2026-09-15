import cv2 # to read in data from the webcam
import mediapipe as mp # to label different body parts given an image of a person
import csv # to organize the data
import sklearn # to split the dataset into train, cross validation and test sets
import numpy as np # for matrices and vector operations
import time # to keep track of posture every 30s
import plyer # to notify the user
from mediapipe.tasks.python.vision import PoseLandmarksConnections # contains predefined connections between body parts
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from collections import deque
from plyer import notification

BaseOptions = mp.tasks.BaseOptions
base_options = BaseOptions(model_asset_path = "pose_landmarker_full.task") # uses a trained model to identify the body parts
options = mp.tasks.vision.PoseLandmarkerOptions(base_options = base_options)
landmarker = mp.tasks.vision.PoseLandmarker.create_from_options(options)

def collect_data(capture_rate = 100, print_image_count = True):
    camera = cv2.VideoCapture(0)

    recording = None
    good_posture = []
    bad_posture = []

    while True: # while loop is required to continuously display the frames of the video
        success, frame = camera.read()

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) # cv2 uses BGR, so convert to RGB for other libraries
        mp_image = mp.Image(image_format = mp.ImageFormat.SRGB, data = frame_rgb)

        results = landmarker.detect(mp_image)

        if results.pose_landmarks: # proceeds if it detects a person, i.e, if results is not an empty list
            landmarks = results.pose_landmarks[0] # gives the coordinates of the body parts of the first (0 indexed) detected person
            connections = PoseLandmarksConnections.POSE_LANDMARKS # gives pairs of connected body parts

            mp.tasks.vision.drawing_utils.draw_landmarks(frame, landmarks, connections) # to draw the points and connections between body parts

            left_shoulder, right_shoulder = landmarks[11], landmarks[12] # to calculate mean of shoulder coordinates
            shoulder_mean_x = (left_shoulder.x + right_shoulder.x) / 2
            shoulder_mean_y = (left_shoulder.y + right_shoulder.y) / 2
            shoulder_mean_z = (left_shoulder.z + right_shoulder.z) / 2
            shoulder_distance = ((left_shoulder.x - right_shoulder.x) ** 2 +
                                 (left_shoulder.y - right_shoulder.y) ** 2 +
                                 (left_shoulder.z - right_shoulder.z) ** 2
            ) ** 0.5 # for scaling down the coordinates

            normalized_landmarks = [] # to store the new landmarks. Resets every frame

            for landmark in landmarks[:13]: # we normalize as posture shouldn't be affected by simply shifting our position. The first 13 landmarks cover the face and the shoulders
                normalized_x = (landmark.x - shoulder_mean_x) / shoulder_distance
                normalized_y = (landmark.y - shoulder_mean_y) / shoulder_distance
                normalized_z = (landmark.z - shoulder_mean_z) / shoulder_distance
                normalized_landmarks.append((normalized_x, normalized_y, normalized_z))

            if recording == "good posture":
                good_posture.append(normalized_landmarks)
            elif recording == "bad posture":
                bad_posture.append(normalized_landmarks)

        cv2.imshow("Camera", frame)

        key = cv2.waitKey(capture_rate)

        if key == ord("g"): # to control the data being saved or to stop or to quit
            recording = "good posture"
        elif key == ord("b"):
            recording = "bad posture"
        elif key == ord("s"):
            recording = None
        elif key == ord("q"):
            break
        if print_image_count:
                print(f"Good, Bad: {len(good_posture)}, {len(bad_posture)}") # to see if pressed keys are being detected and the count

    camera.release()
    cv2.destroyAllWindows()

    return good_posture, bad_posture



def save_data_csv(good_posture, bad_posture, filename = "posture_data.csv"):
    with open(filename, "w", newline="") as file: # to write posture data in a file
        writer = csv.writer(file)

        header = []
        for i in range(13):
            header.extend([
                f"landmark_{i}_x",
                f"landmark_{i}_y",
                f"landmark_{i}_z"
            ])
        header.append("label")
        writer.writerow(header)

        for pose in good_posture:
            row = []
            for landmark in pose:
                row.extend(landmark)
            row.append(1) # good posture is labeled as 1
            writer.writerow(row)

        for pose in bad_posture:
            row = []
            for landmark in pose:
                row.extend(landmark)
            row.append(0) # bad posture is labeled as 0
            writer.writerow(row)



def load_data_csv(filename = "posture_data.csv"):
    with open(filename, "r") as file: # to save the dataset
        reader = csv.reader(file)
        header = next(reader) # simply to skip the header row
        x = []
        y = []

        for row in reader:
            coordinates = []
            for value in row[:-1]:
                coordinates.append(float(value))

            x.append(coordinates)
            y.append(int(row[-1]))

    x = np.array(x)
    y = np.array(y)

    return x, y



def train_model(x, y, test_size = 0.2, random_state = 42):
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = test_size, random_state = random_state) # now we build the good/bad posture classifier model using scikit-learn

    model = MLPClassifier(
        hidden_layer_sizes = (32,16),
        activation = "relu",
        solver = "adam",
        alpha = 0.0001,
        max_iter = 40,
        random_state = 0
    )

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)

    model.fit(x_train, y_train)

    print(f"Model's (Threshold = 0.5) score on the test set is :{model.score(x_test, y_test)}")

    return model, scaler, x_train, x_test, y_train, y_test



def predict_webcam(model, scaler, threshold = 0.5, capture_rate = 100):
    camera = cv2.VideoCapture(0)

    recent_poses = deque(maxlen = 300) # to keep track of the 300 most recent poses, i.e, the last 30s

    last_check = time.time()

    while True: # while loop is required to continuously display the frames of the video
        success, frame = camera.read()

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) # cv2 uses BGR, so convert to RGB for other libraries
        mp_image = mp.Image(image_format = mp.ImageFormat.SRGB, data = frame_rgb)

        results = landmarker.detect(mp_image)

        if results.pose_landmarks: # proceeds if it detects a person, i.e, if results is not an empty list
            landmarks = results.pose_landmarks[0] # gives the coordinates of the body parts of the first (0 indexed) detected person
            connections = PoseLandmarksConnections.POSE_LANDMARKS # gives pairs of connected body parts

            mp.tasks.vision.drawing_utils.draw_landmarks(frame, landmarks, connections) # to draw the points and connections between body parts

            left_shoulder, right_shoulder = landmarks[11], landmarks[12] # to calculate mean of shoulder coordinates
            shoulder_mean_x = (left_shoulder.x + right_shoulder.x) / 2
            shoulder_mean_y = (left_shoulder.y + right_shoulder.y) / 2
            shoulder_mean_z = (left_shoulder.z + right_shoulder.z) / 2
            shoulder_distance = ((left_shoulder.x - right_shoulder.x) ** 2 +
                                 (left_shoulder.y - right_shoulder.y) ** 2 +
                                 (left_shoulder.z - right_shoulder.z) ** 2
            ) ** 0.5 # for scaling down the coordinates

            normalized_landmarks = [] # to store the new landmarks. Resets every frame

            for landmark in landmarks[:13]: # we normalize as posture shouldn't be affected by simply shifting our position. The first 13 landmarks cover the face and the shoulders
                normalized_x = (landmark.x - shoulder_mean_x) / shoulder_distance
                normalized_y = (landmark.y - shoulder_mean_y) / shoulder_distance
                normalized_z = (landmark.z - shoulder_mean_z) / shoulder_distance
                normalized_landmarks.append((normalized_x, normalized_y, normalized_z))

            coordinates = []

            for landmark in normalized_landmarks:
                coordinates.extend(landmark)

            coordinates = np.array(coordinates)
            coordinates = coordinates.reshape(1, -1) # model expects a 2D array, i.e, (1, 39) not (39,)

            coordinates = scaler.transform(coordinates)

            # prediction = model.predict(coordinates)[0] # we do [0] to make array([ans]) into ans
            prediction = model.predict_proba(coordinates)[0][1]  # gives probability of 1

            if prediction >= threshold:
                print("good posture")
                recent_poses.append(1)
            elif prediction < threshold:
                print("bad posture")
                recent_poses.append(0)

            bad_count = len(recent_poses) - sum(recent_poses) # number of bad poses in the most recent 300 poses

            # print(bad_count, time.time() - last_check)

            if time.time() - last_check >= 30: # checks for bad posture every 30s after it detects it
                if bad_count >= 225: # if 225 / 300 poses are bad, i.e, 75%
                    notification.notify(
                        title = "Posture Reminder",
                        message = "You've been sitting in a bad posture for quite some time.",
                        timeout = 5
                    )
                    last_check = time.time() # resets the countdown when bad pose is detected

        cv2.imshow("Camera", frame)

        key = cv2.waitKey(capture_rate)

        if key == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()



# gp, bp = collect_data()
# save_data_csv(gp, bp)

x, y = load_data_csv()
model, scaler, x_train, x_test, y_train, y_test = train_model(x, y)
predict_webcam(model, scaler)