# Conda Installation Guide for ResShift (Custom User Installation)

Since we are working inside a shared project directory, permission conflicts can occur when one user tries to modify files created by another, for example when running pip install inside a Conda environment created by someone else. For this reason, it is recommended to create your own Conda installation. This guide walks you through the setup.

---

# Step 1. Prepare `environment.yaml`

Create an `environment.yaml` file that contains all required libraries. The following version is provided by DLR and is identical to the reference configuration used in `resshift_copy`. Place the file in the same directory where you will put `installer.sh`.

```yaml
name: resshift_copy
channels:
  - conda-forge
dependencies:
  - _libgcc_mutex=0.1=conda_forge
  - _openmp_mutex=4.5=2_gnu
  - bzip2=1.0.8=h4bc722e_7
  - ca-certificates=2025.8.3=hbd8a1cb_0
  - ld_impl_linux-64=2.44=h1423503_1
  - libexpat=2.7.1=hecca717_0
  - libffi=3.4.6=h2dba641_1
  - libgcc=15.1.0=h767d61c_4
  - libgcc-ng=15.1.0=h69a702a_4
  - libgomp=15.1.0=h767d61c_4
  - liblzma=5.8.1=hb9d3cd8_2
  - libnsl=2.0.1=hb9d3cd8_1
  - libsqlite=3.50.4=h0c1763c_0
  - libuuid=2.38.1=h0b41bf4_0
  - libxcrypt=4.4.36=hd590300_1
  - libzlib=1.3.1=hb9d3cd8_2
  - ncurses=6.5=h2d0b736_3
  - openssl=3.5.2=h26f9b46_0
  - pip=25.2=pyh8b19718_0
  - python=3.10.18=hd6af730_0_cpython
  - readline=8.2=h8c095d6_2
  - setuptools=80.9.0=pyhff2d567_0
  - tk=8.6.13=noxft_hd72426e_102
  - wheel=0.45.1=pyhd8ed1ab_1
  - pip:
      - absl-py==2.3.1
      - affine==2.4.0
      - aiofiles==23.2.1
      - aiohappyeyeballs==2.6.1
      - aiohttp>=3.12.0
      - aiosignal==1.4.0
      - albumentations==1.3.1
      - altair==5.5.0
      - annotated-types==0.7.0
      - antlr4-python3-runtime==4.9.3
      - anyio==4.10.0
      - async-timeout==5.0.1
      - attrs==25.3.0
      - boto3==1.40.40
      - botocore==1.40.40
      - branca==0.8.1
      - cachetools==5.5.2
      - certifi==2025.8.3
      - charset-normalizer==3.4.3
      - click==8.2.1
      - click-plugins==1.1.1.2
      - cligj==0.7.2
      - contourpy==1.3.2
      - cycler==0.12.1
      - datasets==4.1.1
      - decorator==5.2.1
      - dill==0.4.0
      - einops==0.8.1
      - exceptiongroup==1.3.0
      - fastapi==0.116.1
      - ffmpy==0.6.1
      - filelock==3.18.0
      - folium==0.19.7
      - fonttools==4.59.0
      - frozenlist==1.7.0
      - fsspec>=2025.0.0
      - gcsfs>=2025.0.0
      - geographiclib==2.1
      - geopandas==1.1.1
      - geopy==2.4.1
      - google-api-core==2.25.1
      - google-auth==2.40.3
      - google-auth-oauthlib==1.2.2
      - google-cloud-core==2.4.3
      - google-cloud-storage>=3.0.0
      - google-crc32c==1.7.1
      - google-resumable-media==2.7.2
      - googleapis-common-protos==1.70.0
      - gradio==3.50.0
      - gradio-client==0.6.1
      - grpcio==1.74.0
      - h11==0.16.0
      - hf-xet==1.1.7
      - httpcore==1.0.9
      - httpx==0.28.1
      - huggingface-hub==0.34.4
      - idna==3.10
      - imageio==2.37.0
      - importlib-resources==6.5.2
      - jinja2==3.1.6
      - jmespath==1.0.1
      - joblib==1.5.1
      - jsonschema==4.25.0
      - jsonschema-specifications==2025.4.1
      - kiwisolver==1.4.9
      - lazy-loader==0.4
      - loguru==0.7.3
      - loralib==0.1.2
      - lpips==0.1.4
      - markdown==3.8.2
      - markupsafe==2.1.5
      - matplotlib==3.10.5
      - mpmath==1.3.0
      - multidict>=6.4.0
      - multiprocess==0.70.16
      - narwhals==2.1.0
      - networkx==3.4.2
      - numpy==1.25.2
      - nvidia-cublas-cu12==12.1.3.1
      - nvidia-cuda-cupti-cu12==12.1.105
      - nvidia-cuda-nvrtc-cu12==12.1.105
      - nvidia-cuda-runtime-cu12==12.1.105
      - nvidia-cudnn-cu12==8.9.2.26
      - nvidia-cufft-cu12==11.0.2.54
      - nvidia-curand-cu12==10.3.2.106
      - nvidia-cusolver-cu12==11.4.5.107
      - nvidia-cusparse-cu12==12.1.0.106
      - nvidia-nccl-cu12==2.18.1
      - nvidia-nvjitlink-cu12==12.9.86
      - nvidia-nvtx-cu12==12.1.105
      - oauthlib==3.3.1
      - omegaconf==2.3.0
      - opencv-python==4.11.0.86
      - opencv-python-headless==4.11.0.86
      - orjson==3.11.1
      - packaging==25.0
      - pandas==2.3.1
      - pillow==10.4.0
      - propcache==0.3.2
      - proto-plus==1.26.1
      - protobuf>=6.30.0
      - pyarrow==21.0.0
      - pyasn1==0.6.1
      - pyasn1-modules==0.4.2
      - pydantic==2.11.7
      - pydantic-core==2.33.2
      - pydub==0.25.1
      - pyogrio==0.11.1
      - pyparsing==3.2.3
      - pyproj==3.7.1
      - pystac>=1.11.1
      - pystac-client==0.9.0
      - python-dateutil==2.9.0.post0
      - python-multipart==0.0.20
      - pytz==2025.2
      - pyyaml==6.0.2
      - qudida==0.0.4
      - rasterio==1.4.3
      - referencing==0.36.2
      - requests==2.32.4
      - requests-oauthlib==2.0.0
      - rioxarray==0.19.0
      - rpds-py==0.27.0
      - rsa==4.9.1
      - s3transfer==0.14.0
      - safetensors==0.6.2
      - scikit-image==0.24.0
      - scikit-learn==1.7.1
      - scipy==1.9.3
      - semantic-version==2.10.0
      - shapely>=2.1.0
      - six==1.17.0
      - sniffio==1.3.1
      - starlette==0.47.2
      - sympy==1.14.0
      - tensorboard==2.20.0
      - tensorboard-data-server==0.7.2
      - threadpoolctl==3.6.0
      - tifffile==2025.5.10
      - timm==1.0.19
      - torch==2.1.1
      - torchrun-jsc==0.0.18
      - torchvision==0.16.1
      - tqdm==4.67.1
      - triton==2.1.0
      - typing-extensions==4.14.1
      - typing-inspection==0.4.1
      - tzdata==2025.2
      - urllib3==2.5.0
      - usgsxplore==1.0.6
      - uvicorn==0.35.0
      - websockets==11.0.3
      - werkzeug==3.1.3
      - xarray==2025.6.1
      - xformers==0.0.23
      - xxhash==3.5.0
      - xyzservices==2025.4.0
      - yarl==1.20.1
```

---

# Step 2. Create `installer.sh`

Create an `installer.sh` script in the same folder as `environment.yaml`.

```bash
#!/bin/bash

set -e

CONDA_INSTALL_PATH=$PROJECT/Conda    # adjust this
ENV_FILE="./environment.yaml"

echo "Installing Conda at $CONDA_INSTALL_PATH"

INSTALLER_SCRIPT="Miniforge3-Linux-x86_64.sh"
wget -q https://github.com/conda-forge/miniforge/releases/latest/download/$INSTALLER_SCRIPT

echo "Running non interactive install..."
bash "$INSTALLER_SCRIPT" -b -p "$CONDA_INSTALL_PATH"

echo "Cleaning up installer..."
rm "$INSTALLER_SCRIPT"

echo "Recreating resshift_copy environment..."
"$CONDA_INSTALL_PATH/bin/conda" env create -f "$ENV_FILE"

echo "To use the new installation, run: source ~/.bashrc"
```

Adjust the line

```
CONDA_INSTALL_PATH=$PROJECT/Conda
```

to your desired installation directory, for example

```
CONDA_INSTALL_PATH=/p/project1/hai_1121/workspace_ming/Conda
```

Both `installer.sh` and `environment.yaml` must be placed in the same directory.

---

# Step 3. Run the Installer

```bash
sh installer.sh
```

This step downloads Miniforge, installs Conda into your chosen directory, and builds the environment. The process may take some time.

---

# Step 4. Initialize Conda

After installation completes, run

```bash
[CONDA_INSTALL_PATH]/bin/conda init bash
source ~/.bashrc
```

For example,

```bash
/p/project1/hai_1121/workspace_ming/Conda/bin/conda init bash
source ~/.bashrc
```

This command updates your shell configuration so that the new Conda installation becomes the default.

---

# Step 5. Verify the Installation

Check that Python comes from your custom Conda path.

```bash
which python
```

The output should show something like

```
/p/project1/hai_1121/workspace_ming/Conda/bin/python
```

which confirms that your environment is correctly linked.

---

# Step 6. Activate the Environment

Activate the ResShift environment with

```bash
conda activate resshift_copy
```

Any additional package you install will now be stored inside the directory defined by your `CONDA_INSTALL_PATH`.
