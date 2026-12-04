"""CRS and coordinate-conversion tests for the spatial pipeline."""
from __future__ import annotations

from pyproj import Transformer

from src.config.settings import config, resolve_metric_crs


def test_resolve_metric_crs_for_example_site_northern_hemisphere() -> None:
    assert resolve_metric_crs(lon=103.5154447, lat=1.7266279) == "EPSG:32648"


def test_resolve_metric_crs_for_buenos_aires_southern_hemisphere() -> None:
    assert resolve_metric_crs(lon=-58.3816, lat=-34.6037) == "EPSG:32721"


def test_example_site_utm_to_wgs84_reference_point() -> None:
    transformer = Transformer.from_crs("EPSG:32648", config.Spatial.BASE_CRS, always_xy=True)
    lon, lat = transformer.transform(334862.0966524272, 190909.31397249698)
    assert lat == 1.7266279
    assert lon == 103.5154447
