# CountOCC



## 1. Dataset Preparation

- **FSC-147-OCC** (occlusion-augmented FSC-147)
- **CARPK-OCC** (occlusion-augmented CARPK)
- **CAPTURE-Real**

Please obtain these datasets following the original dataset authors’ instructions and licenses.

```text
<repo-root>/
  data/
    FSC147_OCC/
      images/
      annotations/
        fsc147_val_occ.json
        fsc147_test_occ.json
    CARPK_OCC/
      images/
      carpk_occ.json
    Capture/
      real_dataset/
      real_dataset.json


## 2. System Requirements

The code has been tested with the following setup:

OS: Ubuntu (recent LTS versions)

Compiler: GCC 11.3 and 11.4

Python: 3.9.19

GPU: CUDA-capable GPU (recommended)

Environment manager: Anaconda or Miniconda


3. Installation
3.1 Install GCC and build tools (Ubuntu)
sudo apt update
sudo apt install build-essential
