import h5py
import filter
import cv2

hh = "science/LSAR/RIFG/swaths/frequencyA/interferogram/HH/wrappedInterferogram"
coherence = "science/LSAR/RIFG/swaths/frequencyA/interferogram/HH/coherenceMagnitude"


with h5py.File("../../inputs/swiss_alps.h5") as file:
    #file.visititems(print)
    data = {
        "img": file[hh][()],
        "img_type": file[hh].dtype,
        "coherence": file[coherence][()],
        "coherence_type": file[coherence].dtype
    }

    real = data["img"].real

    print(file[hh].dtype)
    print(file[coherence].dtype)


print(data["img"])
cv2.imshow("Real", data["img"].real)
cv2.waitKey(0)
cv2.imshow("Imaginary", data["img"].imag)
cv2.waitKey(0)

cv2.imshow("Coherence", data["coherence"].real)
cv2.waitKey(0)