"""
bev_maps

Ego-centred BEV map rasters from OpenDRIVE (spec §6.4): XML parsing, reference-line
sampling, lane polygons, class layers, rasterisation and per-class validity.

Frame note: OpenDRIVE is right-handed (x east, y north). CARLA mirrors y, so our
right-handed global frame (CARLA y -> -y) coincides with OpenDRIVE coordinates.
VERIFY (spec §22): overlay one raster on a rendered top view.
"""
