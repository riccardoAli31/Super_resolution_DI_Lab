from PIL import Image
import numpy as np

def downsample_image(img, scale_factor=4, BGR=True):
    """
    Downsamples an image by a specific scale factor using PIL Bilinear interpolation.
    
    Args:
        img: Input image (PIL Image or numpy array [H, W, C])
        scale_factor (int): Downsampling factor (default: 4 for 2.5m -> 10m)
        BGR (bool): If True, returns BGR (standard for cv2/util_image). 
                    If False, returns RGB.
                    
    Returns:
        numpy array: Downsampled image [H_new, W_new, C] (uint8)
    """
    # Convert numpy to PIL if needed
    if isinstance(img, np.ndarray):
        # Determine if input is RGB or BGR? 
        # Usually util_image loads as RGB float [0-1] or [0-255].
        # But this function expects an image to resize.
        # Let's handle standard uint8 input.
        if img.dtype != np.uint8:
             img = (img * 255).clip(0, 255).astype(np.uint8)
        img = Image.fromarray(img)
    
    width, height = img.size
    new_size = (width // scale_factor, height // scale_factor)
    
    # Use BILINEAR as per reference implementation
    resized = img.resize(new_size, Image.BILINEAR)
    arr = np.array(resized)
    
    if BGR:
        arr = arr[..., ::-1]  # RGB -> BGR
        
    return arr
