"""SAM-Based Parcel Detection (E12) — architectural scaffolding.

Uses Meta's Segment Anything Model (SAM2) for zero-shot land parcel delineation
from Sentinel-2 satellite imagery. Based on state-of-the-art research:
  - SAM2 + TabPFN: 97.7% of fully supervised performance (2026)
  - EEDNet: edge-direction network for vector polygon generation (2025)
  - TempAgriBound: 3D U-Net + Sentinel-2 time series (2026)

Pipeline:
  1. Download Sentinel-2 L2A tile for the swarm cell coordinates
  2. Generate prompt points from known parcel coordinates or catalyst anchors
  3. Run SAM2 inference to segment parcel boundaries
  4. Extract GeoJSON polygons with area, centroid, land cover type
  5. Store parcel geometries in KG as spatial entities

Dependencies: segment-anything, torch, rasterio, sentinelhub
Status: Scaffolding — implementation pending model download + GPU access
"""
from __future__ import annotations

from typing import Any


def segment_parcels_sam(
    image_path: str,
    prompt_points: list[tuple[float, float]],
    *,
    model_type: str = "vit_h",
    confidence_threshold: float = 0.7,
) -> list[dict[str, Any]]:
    """Segment land parcels from a satellite image using SAM2.

    Args:
        image_path: Path to the satellite image (GeoTIFF or PNG)
        prompt_points: List of (lat, lon) prompt points for SAM
        model_type: SAM model variant (vit_h, vit_l, vit_b)
        confidence_threshold: Minimum confidence for polygon inclusion

    Returns:
        List of parcel dicts with: polygon_geojson, area_sqm, centroid, land_cover
    """
    try:
        import numpy as np
        from PIL import Image

        # Placeholder: full SAM2 integration requires model download
        # from https://github.com/facebookresearch/segment-anything-2
        img = Image.open(image_path)
        img_array = np.array(img)

        # Stub: return empty until SAM2 model is available
        return []
    except ImportError:
        raise ImportError(
            "segment-anything + torch required for E12. "
            "Install with: pip install segment-anything torch torchvision"
        )
    except Exception:
        return []


def download_sentinel_tile(
    lat: float, lon: float, *, resolution: int = 10, max_cloud_cover: float = 20.0
) -> str | None:
    """Download a Sentinel-2 L2A tile for the given coordinates.

    Uses the Copernicus Data Space Ecosystem (free, no API key for low volume).

    Args:
        lat, lon: Center coordinates of the area of interest
        resolution: Spatial resolution in meters (10, 20, 60)
        max_cloud_cover: Maximum cloud cover percentage

    Returns:
        Path to downloaded GeoTIFF file, or None on failure
    """
    try:
        from sentinelhub import (
            BBox,
            CRS,
            DataCollection,
            SentinelHubRequest,
            SHConfig,
            bbox_to_dimensions,
        )

        config = SHConfig()
        config.sh_client_id = ""
        config.sh_client_secret = ""

        bbox = BBox(
            bbox=[lon - 0.05, lat - 0.05, lon + 0.05, lat + 0.05],
            crs=CRS.WGS84,
        )
        size = bbox_to_dimensions(bbox, resolution=resolution)

        request = SentinelHubRequest(
            data_folder="/tmp/sentinel",
            evalscript="""
                //VERSION=3
                function setup() {
                    return { input: ["B04","B03","B02"], output: { bands: 3 } };
                }
                function evaluatePixel(sample) {
                    return [2.5*sample.B04, 2.5*sample.B03, 2.5*sample.B02];
                }
            """,
            input_data=[
                SentinelHubRequest.input_data(
                    data_collection=DataCollection.SENTINEL2_L2A,
                    maxcc=max_cloud_cover / 100,
                )
            ],
            responses=[SentinelHubRequest.output_response("default", "image/png")],
            bbox=bbox,
            size=size,
            config=config,
        )
        return request.get_data(save_data=True)[0]  # type: ignore
    except ImportError:
        return None
    except Exception:
        return None


__all__ = ["segment_parcels_sam", "download_sentinel_tile"]
