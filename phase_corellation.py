import cv2
import numpy as np
def phase_correlation ( img1 , img2 ) :
    """ Compute Phase Correlation to verify alignments & find
    translation ."""
    h , w = img1 . shape
    win = np . outer ( np . hanning ( h ) , np . hanning ( w ) )
    i1 , i2 = ( img1 - np . mean ( img1 ) ) * win , ( img2 - np . mean ( img2 ) ) * win
    F1 , F2 = np . fft . fft2 ( i1 ) , np . fft . fft2 ( i2 )
    cross_power = F1 * np . conj ( F2 )
    R = cross_power / ( np .abs( cross_power ) + 1e-8)
    return np . fft . fftshift ( np . fft . ifft2 ( R ) . real )