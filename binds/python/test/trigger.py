import h5py
import filter
import cv2
import numpy
import matplotlib.pyplot as plt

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

    cv2.imshow(f"{str} Heatmap", heatmap)
    cv2.waitKey(0)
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




# show("Real", data["img"].real)
# show("Imaginary", data["img"].imag)
# show("Coherence", data["coherence"])
print(data["img"].dtype)

phase = filter.interferogram.gen_phase(data["img"])
print(phase)
sep("phase")
# show("Phase", phase)

# count, bins = numpy.histogram(phase, bins = 500)
# plt.stairs(count, bins)
# plt.hist(bins[:-1], bins, weights = count)
# plt.show()

e_pow_phase = filter.e_pow_phase(phase)
sep("pow phase")

e_pow_phase_real, e_pow_phase_imag = take_complex(e_pow_phase)
print(e_pow_phase)

# show("e^psi real", numpy.array(e_pow_phase_real))
# show("e^psi imag", numpy.array(e_pow_phase_imag))

e_mean_phase = filter.e_mean_phase(e_pow_phase)
sep("mean phase")

e_mean_real, e_mean_imag = take_complex(e_mean_phase)

print(e_mean_phase)
#show("real mean phase", e_mean_real)
#show("imag mean phase", e_mean_imag)

cv2.imshow(f"Real mean phase", numpy.asarray(e_mean_real))
cv2.waitKey(0)