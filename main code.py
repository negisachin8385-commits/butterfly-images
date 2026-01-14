import cv2
import matplotlib.pyplot as plt
import numpy as np
image=cv2.imread("titli.jpeg")
cv2.imshow("butterfly",image)
cv2.waitKey(0)

print(image) 
print("image.shape",image.shape)

# resize image
resize_image=cv2.resize(image,(150,150))
cv2.imshow("resize image",resize_image) # resize image is title
cv2.waitKey(0)
print("resize_image.shape",resize_image.shape) # print show pixels

# Gray image

gray_image = cv2.cvtColor(resize_image, cv2.COLOR_BGR2GRAY)
cv2.imshow('Grayscale', gray_image)  # grayscale is title 
cv2.waitKey(0)
print(gray_image) # it shows pixels
print("gray_image.shape",gray_image.shape)

# convert image BGR into RGB
image_rgb = cv2.cvtColor(resize_image, cv2.COLOR_BGR2RGB)
cv2.imshow('rgb',image_rgb) # rgb is title 
cv2.waitKey()

# convert image BGR into HSV
image_hsv = cv2.cvtColor(resize_image, cv2.COLOR_BGR2HSV)
cv2.imshow("hsv",image_hsv)
cv2.waitKey()

# convert image BGR into GRAY
image_gray = cv2.cvtColor(resize_image, cv2.COLOR_BGR2GRAY)
cv2.imshow("gray",image_gray)
cv2.waitKey()

# Rotate image
print('------------rotate image -------------')
rotated_90=cv2.rotate(resize_image,cv2.ROTATE_90_CLOCKWISE)
cv2.imshow("rotated90", rotated_90)
cv2.waitKey()

rotated_180=cv2.rotate(resize_image,cv2.ROTATE_180)
cv2.imshow("rotated180",rotated_180)
cv2.waitKey()

rotated_270=cv2.rotate(resize_image,cv2.ROTATE_90_COUNTERCLOCKWISE)
cv2.imshow("rotated270",rotated_270)
cv2.waitKey()

# plot all the images in subplots

plt.subplot(2,2,1)
plt.imshow(resize_image)
plt.title("resize image")
plt.axis("off")

plt.subplot(2,2,2)
plt.imshow(rotated_90)
plt.title("rotated90")
plt.axis("off")

plt.subplot(2,2,3)
plt.imshow(rotated_180)
plt.title("rotated180")
plt.axis("off")

plt.subplot(2,2,4)
plt.imshow(rotated_270)
plt.title("rotated270")
plt.axis("off")

plt.suptitle("image processing")
plt.show()

# plot image in subplot  
plt.subplot(2,2,1)
plt.imshow(resize_image)
plt.title("resize image")
plt.axis("off")

plt.subplot(2,2,2)
plt.imshow(image_rgb)
plt.title("image rgb")
plt.axis("off")

plt.subplot(2,2,3)
plt.imshow(image_gray,cmap="gray") # in matplotlib gray color not show, cmap for gray color  
plt.title("image_gray")
plt.axis("off")

plt.subplot(2,2,4)
plt.imshow(image_hsv)
plt.title("image_hsv")
plt.axis("off")

plt.suptitle("image processing")
plt.show()

# edge detetion method
edges= cv2.Canny(resize_image, 50,150) # 50 is mean, 150 is std dev 
cv2.imshow("edge",edges)
cv2.waitKey()

# gaussian noise
mean=0
std_dev=0.5
gaussian_noise=np.random.normal(mean,std_dev,(150,150,3)).astype(np.uint8)
noisy_image= cv2.add(resize_image.astype(np.uint8),gaussian_noise)
cv2.imshow("gaussian noise",noisy_image)
cv2.waitKey()

# salt and pepper noise 
def add_salt_and_pepper_noise(image,noise_ratio=0.03):
    noisy_image=image.copy()
    h,w,c=noisy_image.shape # h= height, w= weight, c= channel, for total no of pixels
    num_noisy_pixels=int(h * w * noise_ratio)

    for _ in range(num_noisy_pixels):
        row, col= np.random.randint(0,h), np.random.randint(0,w)
        if np.random.rand() < 0.5:
            noisy_image[row,col]=[0,0,0]  # pepper (black pixel)
        else:
            noisy_image[row,col]=[255,255,255] # salt (white pixel)
    return noisy_image

sp_noisy=add_salt_and_pepper_noise(resize_image)
cv2.imshow("Salt and Pepper Noise", sp_noisy)        
cv2.waitKey()

# possion noise
def add_poisson_noise(resize_image):
    noisy=np.random.poisson(resize_image)
    noisy=np.clip(noisy, 0,255).astype(np.uint8) # 0-255 range of pixels
    return noisy

possion_noisy=add_poisson_noise(resize_image)
cv2.imshow("Poisson Noise",possion_noisy)
cv2.waitKey(0)

# Gaussian filter for  gaussian noise
sigma=1.5
gaussian_denoised=cv2.GaussianBlur(noisy_image,(5,5),sigma)
cv2.imshow("gaussian filter",gaussian_denoised)
cv2.waitKey(0)

# Median filter for salt and pepper noise
kernel_size=7 # size of the neighborhood
median_denoised=cv2.medianBlur(sp_noisy,kernel_size)
cv2.imshow("median filter",median_denoised)
cv2.waitKey(0)

# mean filter for possion noise 
mean_filtered=cv2.blur(possion_noisy,(5,5)) # where 5,5 is height and weight of filter 
cv2.imshow("mean filter",mean_filtered)
cv2.waitKey()


