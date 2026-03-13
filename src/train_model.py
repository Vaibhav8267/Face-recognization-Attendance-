import face_recognition
import os
import pickle
import cv2

dataset_path = "dataset"

encodings = []
names = []

print("Training model...")

for person in os.listdir(dataset_path):

    person_path = os.path.join(dataset_path, person)

    for img in os.listdir(person_path):

        img_path = os.path.join(person_path, img)

        try:
            # read image with OpenCV
            image = cv2.imread(img_path)

            # convert BGR → RGB
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            face_encoding = face_recognition.face_encodings(rgb)

            if len(face_encoding) > 0:
                encodings.append(face_encoding[0])
                names.append(person)

        except:
            print("Skipping invalid image:", img_path)

data = {
    "encodings": encodings,
    "names": names
}

os.makedirs("models", exist_ok=True)

with open("models/face_model.pkl", "wb") as f:
    pickle.dump(data, f)

print("Model trained successfully")