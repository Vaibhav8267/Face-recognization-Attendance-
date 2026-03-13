import cv2

for i in range(5):
    cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
    ret, frame = cap.read()

    if ret:
        print("Camera working on index:", i)
        cv2.imshow("Camera", frame)
        cv2.waitKey(0)
        break

    cap.release()

cv2.destroyAllWindows()