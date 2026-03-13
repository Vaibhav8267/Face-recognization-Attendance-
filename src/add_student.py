import cv2
import os

name = input("Enter student name: ")

dataset_path = "dataset/" + name

os.makedirs(dataset_path, exist_ok=True)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

count = 0

print("Capturing images... Press ESC to stop")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    cv2.imshow("Capture Face", frame)

    img_path = f"{dataset_path}/img{count}.jpg"
    cv2.imwrite(img_path, gray)

    count += 1

    if count >= 30:
        break

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()

print("Student added successfully!")