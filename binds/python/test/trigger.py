import h5py
import filter
import cv2

hh = "science/LSAR/RIFG/swaths/frequencyA/interferogram/HH/wrappedInterferogram"
coherence = "science/LSAR/RIFG/swaths/frequencyA/interferogram/HH/coherenceMagnitude"


def show(str, img):
    cv2.imshow(str, img)
    cv2.waitKey(0)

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

filter.sum_as_string(2,2)


show("Real", data["img"].real)
show("Imaginary", data["img"].imag)
show("Coherence", data["coherence"])
