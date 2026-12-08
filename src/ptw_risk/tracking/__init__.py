"""
tracking

360-degree multi-object tracking on equirectangular frames with the external
360_object_tracking package (run in its own conda environment), the ego safety filter and
YOLO fine-tuning with ego classes (spec §11). The tracker always receives the equirect
frame, whatever format the perception model gets.
"""
