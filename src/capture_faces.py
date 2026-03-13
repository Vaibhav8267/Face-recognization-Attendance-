import cv2
import os

name = input("Enter student name: ")

dataset_path = os.path.join("dataset", name)

os.makedirs(dataset_path, exist_ok=True)

cam = cv2.VideoCapture(0)

count = 0
max_images = 30

print("Press ENTER to capture image")

while True:
    ret, frame = cam.read()
    
    cv2.imshow("Capture Faces", frame)

    key = cv2.waitKey(1)

    if key == 13:
        img_path = os.path.join(dataset_path, f"img{count}.jpg")
        cv2.imwrite(img_path, frame)
        print("Saved:", img_path)

        count += 1

    if count >= max_images:
        break

cam.release()
cv2.destroyAllWindows()

print("Face capture complete.")