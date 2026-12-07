# MOTIP

Source archive of [MCG-NJU/MOTIP at ffc0e905ac196a603027eca8d18fb0dff48c8bcc](https://github.com/MCG-NJU/MOTIP/tree/ffc0e905ac196a603027eca8d18fb0dff48c8bcc). The upstream license is in LICENSE.

Local inference changes:

- Model imports use the backend's third_party.motip package. The full DanceTrack checkpoint supplies the ResNet weights, so backbone construction runs offline.
- Deformable attention calls the upstream PyTorch grid_sample implementation in FP32 and restores the model dtype for projection. The native extension is imported only inside its native entry points.
- The adapter sets model precision and evaluation mode once. RuntimeTracker allocates each camera's tensors on the model device, skips ID decoding for empty detections or history, sizes the newborn capacity mask to the newborn count, and raises on duplicate IDs.

The adapter uses the DanceTrack configuration. Checkpoint provenance, the smoke result, and deployment paths are recorded in specs/learnings.md under L7.
