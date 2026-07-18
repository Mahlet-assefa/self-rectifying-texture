import numpy as np
import cv2
import matplotlib.pyplot as plt

# we will create an img with white noise and add gaussian blur to it. 

def generate_image(size, blur_size):

    rng = np.random.default_rng(42)
    raw_noise = rng.random((size, size))
    
    blurred_noise = cv2.GaussianBlur(raw_noise, (blur_size, blur_size), 0)
    
    normalized_image = (blurred_noise - np.min(blurred_noise)) / (np.max(blurred_noise) - np.min(blurred_noise))
    
    return normalized_image

texture = generate_image(512, 15)

plt.figure(figsize=(6, 6))
plt.imshow(texture, cmap='gray')
plt.title("original Texture")
plt.savefig("results/original_img.png")
plt.show()

