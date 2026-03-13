import cv2
import os
import numpy as np
import pandas as pd
import datetime

dataset_path = "dataset"

faces = []
labels = []
names = {}
label_id = 0

print("Loading dataset...")

for person in os.listdir(dataset_path):

    person_path = os.path.join(dataset_path, person)
    names[label_id] = person

    for img in os.listdir(person_path):

        img_path = os.path.join(person_path, img)

        image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        if image is None:
            continue

        faces.append(image)
        labels.append(label_id)

    label_id += 1

faces = np.array(faces)
labels = np.array(labels)

print("Training model...")

model = cv2.face.LBPHFaceRecognizer_create()
model.train(faces, labels)

print("Starting camera...")

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

attendance_file = "attendance/attendance.csv"

try:
    df = pd.read_csv(attendance_file)
except:
    df = pd.DataFrame(columns=["Name","Date","Time"])

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

while True:

    ret, frame = cap.read()

    if not ret:
        print("Camera error")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces_detected = face_cascade.detectMultiScale(gray,1.3,5)

    for (x,y,w,h) in faces_detected:

        face_img = gray[y:y+h, x:x+w]

        label, confidence = model.predict(face_img)

        name = "Unknown"

        if confidence < 80:
            name = names[label]

            now = datetime.datetime.now()
            date = now.strftime("%Y-%m-%d")
            time = now.strftime("%H:%M:%S")

            if name not in df["Name"].values:
                df.loc[len(df)] = [name,date,time]
                df.to_csv(attendance_file,index=False)

                print(name,"attendance marked")

        cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)

        cv2.putText(frame,name,(x,y-10),
                    cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,255,0),2)

    cv2.imshow("Face Recognition Attendance", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
