# Data overview meeting

**Date:** 2025-11-06

## Attendees
- Jakob
- Ming
- Max

## Meeting Type
- [ ] Supervisor Weekly
- [ ] Fournasier Monthly
- [ ] Internal
- [x] Irregular

## Brief Summary

- **Data Access:**
Downloading data is straightforward and requires no special access. The scripts in the `code` folder can be used directly.
- **Coordinate Generation (Stefan):**
We can leverage LLMs to generate specific coordinates based on conditions, for example: *“Provide 100 coordinates for satellite images with 1 m resolution that contain a river.”*
- **File Format Note:**
The documentation states that *“Models do not accept `.tif` files directly.”*
While it’s possible to use NumPy or PyTorch arrays instead of `.png` files, this adds an additional processing layer. Storage is not a concern.
- **NAIP Data Folder:**
`NAIP` = `data_Codrut` folder, though the filenames are not fully traceable.
Stefan mentioned that this folder was copied from earlier work. The metadata files inside are not crucial (coverage information may be inaccurate).
- **Preprocessing:**
Stefan will share code to preprocess images, since image coverage (the non-black area) may sometimes be too low.
- **Training Details (look at the model name):**
    - **ResShift model:** trained on NAIP data for approximately **300 k iterations**.
    - **Autoencoder (with NAIP_FINAL):** trained for around **20 k iterations**.
    - Configuration file path:
    `/p/project1/hai_1121/new_folder/code/ResShift/configs/degrade_swinunet_128_f4.yaml`
- **Jakob’s Summary:**
    
    > "This already works suprisingly good satellite images. We re-trained the diffusion part and Stefan also fine-tuned the auto-encoder.
    > 
    > 
    > For the training process he closely followed the training procedure of the original resshift approach."
    >

## Discussion Points


## Next Steps


## Notes
