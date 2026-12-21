import h5py
import insar_phase_filter as filter
import cv2
import numpy
import matplotlib.pyplot as plt


from scipy.ndimage import uniform_filter

hh = "science/LSAR/RIFG/swaths/frequencyA/interferogram/HH/wrappedInterferogram"
coherence = "science/LSAR/RIFG/swaths/frequencyA/interferogram/HH/coherenceMagnitude"


def take_complex(arr):
    return ([x.real for x in arr], [x.imag for x in arr])

def sep(str):
    print(f"================== Finished {str} ==================")

def show(str, img):
    normalized = ((img - (-numpy.pi)) / (2 * numpy.pi)) * 255
    normalized = numpy.clip(normalized, 0, 255).astype(numpy.uint8)

    heatmap = cv2.applyColorMap(normalized, cv2.COLORMAP_INFERNO)

    #cv2.imwrite(f"{str}.png", img)
    cv2.imwrite(f"{str}_heatmap.png", heatmap)

    #cv2.imshow(f"{str} Heatmap", heatmap)
    #cv2.waitKey(0)
    #cv2.imshow(str, img)
    #cv2.waitKey(0)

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

import cv2
import numpy as np


padded_img = np.pad(np.array(data["img"]), pad_width=int(11/2), mode="symmetric")
padded_coherence = np.pad(np.array(data["coherence"]), pad_width=int(11/2), mode="symmetric")

res = filter.sar_filter(padded_img, size=11, device="single")

print(res)