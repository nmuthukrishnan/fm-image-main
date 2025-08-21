# FM Image Project

## Overview
FM Image is a modular Python framework for generating, masking, and processing synthetic image datasets for various equipment types. It is designed for data scientists and engineers working on computer vision tasks, especially those involving foreign material (FM) detection.

---

## Features
- Modular architecture for easy extension to new equipment types
- Automated dataset generation with masks and annotations
- Configurable via Python and YAML
- Supports batch processing and augmentation

---

## Prerequisites
- Python 3.8+
- Git
- Recommended: virtual environment (venv, conda, etc.)

---

## Installation

1. **Clone the repository:**
   ```sh
   git clone git@github.com:Freshpet/fm-image.git
   cd fm-image
   ```

2. **Set up a virtual environment (recommended):**
   ```sh
   python -m venv .venv
   # Activate on Windows:
   .venv\Scripts\activate
   # Activate on Mac/Linux:
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```sh
   pip install -r requirements.txt
   ```

---

## Directory Structure
```
FM_Image/
├── config/           # Equipment and processing configuration
├── data/             # Input images and masks
├── generators/       # Dataset and mask generation scripts
├── output_auger/     # Example output datasets
├── scripts/          # Utility and orchestration scripts
├── src/              # Core framework code
└── requirements.txt  # Python dependencies
```

---

## Usage

### Generate a Dataset Example
```sh
python scripts/generate_dataset.py
```

### Generate Auger Cart Images with Masks
```sh
python generators/auger_cart/generate_all_with_masks.py
```

### Customization
- Add base images to `data/base_images/<equipment_type>/`
- Add FM images to `data/fm_images/`
- Configure equipment in `config/equipment_config.py`
- Masks should be placed in the appropriate `masks/` directory

---

## Troubleshooting
- **ModuleNotFoundError**: Ensure dependencies are installed and the virtual environment is activated.
- **Permission Denied/Not Found**: Check your working directory and environment activation.
- **Git Issues**: Ensure your local branch is up to date with remote before pushing.

---

## Contributing
Pull requests are welcome. For major changes, please open an issue first to discuss what you would like to change.

---

## License
Distributed under the MIT License. See `LICENSE` for more information.
