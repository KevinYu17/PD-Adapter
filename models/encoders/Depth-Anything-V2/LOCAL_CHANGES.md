# Local modifications for PD-Adapter

This bundled source differs from upstream Depth Anything V2.

Known changes in depth_anything_v2/dpt.py:
- Per-image min-max normalization.
- Seven nonlinear transformations concatenated in a fixed channel order.
- DPTHead returns seven-channel features.
- The depth head uses a fixed output size of 480 by 640.
- The original infer_image helper is not adapted to this seven-channel output.

PD-Adapter calls the modified forward method through models/builder.py.
Do not replace this source with unmodified upstream code.
The exact upstream revision and complete modification history are unknown.
