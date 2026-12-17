import numpy as np
def fft2c(x):
    y = np.fft.fft2(x)
    ki = 0.5*np.fft.fftfreq(x.shape[0]).astype(np.float32)[:, None]; kj = 0.5*np.fft.fftfreq(x.shape[1]).astype(np.float32)[None, :]
    return y*np.exp(-1j*2*np.pi*(ki+kj))
