import cv2
import numpy as np
from scipy import ndimage
from astropy.io import fits
import logging
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.config import UPSCALED_DIR

logger = logging.getLogger(__name__)

def correct_bad_pixels(image, mask=None):
    if mask is None:
        mask = (np.isnan(image)) | (image <= 0)
    
    med_filtered = ndimage.median_filter(image, size=3)
    corrected = np.where(mask, med_filtered, image)
    return corrected

def dark_flat_correction(image, dark=None, flat=None):
    corrected = image.copy()
    if dark is not None:
        corrected -= dark
    if flat is not None:
        flat = np.where(flat == 0, 1e-5, flat)
        corrected /= flat
    return corrected

def remove_noise(image, is_coronal=False):
    img_min, img_max = np.nanmin(image), np.nanmax(image)
    if img_max == img_min:
        return image
    
    img_norm = np.clip((image - img_min) / (img_max - img_min) * 255.0, 0, 255).astype(np.uint8)
    
    if is_coronal:
        img_norm = cv2.GaussianBlur(img_norm, (3, 3), 1.0)
        
    denoised_norm = cv2.fastNlMeansDenoising(img_norm, None, h=10, templateWindowSize=7, searchWindowSize=21)
    
    denoised = (denoised_norm.astype(np.float32) / 255.0) * (img_max - img_min) + img_min
    return denoised

def upscale_image(image, scale=4):
    h, w = image.shape
    new_h, new_w = h * scale, w * scale
    
    upscaled = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
    
    kernel = np.array([[-1, -1, -1],
                       [-1,  9, -1],
                       [-1, -1, -1]])
    sharpened = cv2.filter2D(upscaled, -1, kernel)
    return sharpened

def limb_darkening_correction(image):
    return image

def localize_ar(image):
    mean_val = np.nanmean(image)
    std_val = np.nanstd(image)
    threshold = mean_val + 3 * std_val
    
    mask = image > threshold
    labeled, num_features = ndimage.label(mask)
    
    ars = []
    for i in range(1, num_features + 1):
        ar_pixels = (labeled == i)
        area = np.sum(ar_pixels)
        if area < 10:
            continue
        
        peak_intensity = np.nanmax(image[ar_pixels])
        cy, cx = ndimage.center_of_mass(ar_pixels)
        
        ars.append({
            'centroid_x': cx,
            'centroid_y': cy,
            'area': area,
            'peak_intensity': peak_intensity
        })
    return ars

def process_and_save_image(fits_path, is_coronal=False):
    logger.info(f"Preprocessing image: {fits_path}")
    try:
        with fits.open(fits_path) as hdul:
            header = hdul[0].header
            data = hdul[0].data
            if data is None and len(hdul) > 1:
                data = hdul[1].data
                header.update(hdul[1].header)
                
            if data is None:
                return None
                
            img = correct_bad_pixels(data)
            img = dark_flat_correction(img)
            img = remove_noise(img, is_coronal=is_coronal)
            
            if not is_coronal:
                img = limb_darkening_correction(img)
                
            upscaled = upscale_image(img, scale=4)
            
            ars = []
            if not is_coronal:
                ars = localize_ar(upscaled)
                
            basename = os.path.basename(fits_path)
            out_path = os.path.join(UPSCALED_DIR, f"upscaled_{basename}")
            
            header['NAXIS1'] = upscaled.shape[1]
            header['NAXIS2'] = upscaled.shape[0]
            header['HISTORY'] = 'Upscaled 4x with Lanczos4 and Unsharp Mask'
            
            fits.writeto(out_path, upscaled, header, overwrite=True)
            logger.info(f"Saved upscaled image to {out_path}")
            
            return {
                'original_file': fits_path,
                'upscaled_file': out_path,
                'active_regions': ars
            }
            
    except Exception as e:
        logger.error(f"Failed to preprocess image {fits_path}: {e}")
        return None
