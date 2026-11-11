import h5py
import filter
import cv2
import numpy

hh = "science/LSAR/RIFG/swaths/frequencyA/interferogram/HH/wrappedInterferogram"
coherence = "science/LSAR/RIFG/swaths/frequencyA/interferogram/HH/coherenceMagnitude"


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


show("Real", data["img"].real)
show("Imaginary", data["img"].imag)
show("Coherence", data["coherence"])
print(data["img"].dtype)
print(filter.gen_phase(data["img"]))


phase = filter.gen_phase(data["img"])
show("Phase", phase)
e_pow_phase = filter.e_pow_phase(phase)

e_pow_phase_real = [x.real for x in e_pow_phase]
e_pow_phase_imag = [x.imag for x in e_pow_phase]
print(e_pow_phase)

show("e^psi real", numpy.array(e_pow_phase_real))
show("e^psi imag", numpy.array(e_pow_phase_imag))

print()