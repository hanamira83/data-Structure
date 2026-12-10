
import cv2

fire_cascade = cv2.CascadeClassifier("cascade.xml")

img = cv2.imread("fire.jpg")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

fires = fire_cascade.detectMultiScale(
    gray,
    scaleFactor=1.1,
    minNeighbors=4
)

print("Fire detected:", len(fires))

for (x, y, w, h) in fires:
    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), 2)

cv2.imshow("Fire Detection", img)
cv2.waitKey(0)

cv2.imwrite("fire_detect.jpg", img)