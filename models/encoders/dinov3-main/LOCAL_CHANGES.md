# Local modifications for PD-Adapter

Known modified components:
- dinov3/hub/segmentors.py: local segmentation adapter entry points.
- dinov3/eval/segmentation/models/backbone/dinov3_adapter.py:
  pseudo-depth feature extraction and cross-attention integration.

During release preparation, one indentation error in the depth extractor
initialization was corrected in the staging copy.

The exact upstream revision and complete modification history are unknown.
Retain the DINOv3 license and original copyright notices.
