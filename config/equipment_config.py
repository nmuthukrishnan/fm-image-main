from typing import Dict, Any

# Default settings for all equipment types
DEFAULT_CONFIG = {
    "fm_size": (20, 20),  # Width, Height in pixels
    "min_fm_count": 1,
    "max_fm_count": 3,
    "min_angle": 0,
    "max_angle": 360,
    "image_extensions": [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"],
}

# Equipment-specific configurations
EQUIPMENT_CONFIGS: Dict[str, Dict[str, Any]] = {
    "auger_cart": {
        "name": "auger_cart",
        "description": "Auger cart with three sections for FM placement",
        "bounding_boxes": {
            "cart1": {"left": 760, "top": 660, "right": 1440, "bottom": 1220},
            "cart2": {"left": 1420, "top": 580, "right": 2360, "bottom": 1230},
            "cart3": {"left": 1440, "top": 560, "right": 2380, "bottom": 1240},
        },
        "mask_settings": {
            "image_size": (1920, 2560),
            "ellipses": {
                "cart1": (1000, 1100, 250, 100, 0),
                "cart2": (1900, 900, 150, 70, 0),
                "cart3": (1900, 1050, 150, 70, 0),
            }
        },
        **DEFAULT_CONFIG
    },
    "surge_loader": {
        "name": "surge_loader",
        "description": "Surge loader with only left meat section",
        "bounding_boxes": {
            "left_meat": {"left": 100, "top": 600, "right": 700, "bottom": 1100},  # Left meat area (estimate)
        },
        "mask_settings": {
            "image_size": (1920, 2560),
            "ellipses": {
                "left_meat": (400, 850, 250, 200, 0),  # Ellipse for left meat area (estimate)
            }
        },
        "fm_settings": {
            "left_meat": {
                "min_fm_count": 2,
                "max_fm_count": 4,
                "fm_size": (22, 22),  # Custom FM size for left meat
            }
        },
        **DEFAULT_CONFIG
    }
}

def get_equipment_config(equipment_type: str) -> Dict[str, Any]:
    """Get configuration for specific equipment type."""
    if equipment_type not in EQUIPMENT_CONFIGS:
        raise ValueError(f"Unknown equipment type: {equipment_type}")
    return EQUIPMENT_CONFIGS[equipment_type]

def get_available_equipment_types() -> list:
    """Get list of available equipment types."""
    return list(EQUIPMENT_CONFIGS.keys()) 