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


def to_uint8(img, out_path="imshow_exact.png", window_name="SAR"):
  arr = np.asarray(img)

  if arr.dtype == np.uint8:
    disp_u8 = arr
  else:
    # Match imshow's float behavior: clip [0.0, 1.0] -> 0..255
    arr_f = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
    disp_u8 = (np.clip(arr_f, 0.0, 1.0) * 255.0).astype(np.uint8)

  cv2.imshow(window_name, disp_u8)
  cv2.imwrite(out_path, disp_u8)
  cv2.waitKey(0)
  cv2.destroyAllWindows()

#to_uint8(data["img"].real, "Real.png") 
#to_uint8(data["img"].imag, "Imaginary.png") 


#show("Real", data["img"].real) 
#show("Imaginary", data["img"].imag)
# show("Coherence", data["coherence"])
print(data["img"].dtype)

phase = filter.interferogram.gen_phase(data["img"])
print(phase)
sep("phase")
show("Phase", phase)

to_uint8(phase, "Phase.png") 


# count, bins = numpy.histogram(phase, bins = 500)
# plt.stairs(count, bins)
# plt.hist(bins[:-1], bins, weights = count)
# plt.show()

e_pow_phase = filter.e_pow_phase(phase)
sep("pow phase")

e_pow_phase_real, e_pow_phase_imag = take_complex(e_pow_phase)
print(e_pow_phase)

win = 101
uniform_real = uniform_filter(e_pow_phase_real, size=win)
uniform_imag = uniform_filter(e_pow_phase_imag, size=win)

to_uint8(uniform_real, "Uniform_real.png") 
to_uint8(uniform_imag, "Uniform_imag.png") 


uniform_img = [numpy.asarray([np.complex64(r, i) for r, i in zip(line_r, line_i)]) for line_r, line_i in zip(uniform_real, uniform_imag)]
uniform_phase = filter.interferogram.gen_phase(numpy.array(uniform_img))
show("Uniform", uniform_phase)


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