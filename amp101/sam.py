"""SAM3 on the GPU: one object's mask from a point. Loaded on first use and kept; `segment_point`
returns None when torch, a GPU or the model is missing, and callers fall back to colour."""

import numpy as np

_state = {}


def segment_point(img_bgr: np.ndarray, u: float, v: float, min_score: float = 0.6):
    """The mask (bool, image size) of the object under pixel (u, v) and SAM's own score for it, or None."""
    try:
        import torch
        from transformers import Sam3TrackerModel, Sam3TrackerProcessor

        if "model" not in _state:
            if not torch.cuda.is_available():
                return None
            _state["proc"] = Sam3TrackerProcessor.from_pretrained("facebook/sam3")
            _state["model"] = Sam3TrackerModel.from_pretrained("facebook/sam3", torch_dtype=torch.float16).to("cuda").eval()
        proc, model = _state["proc"], _state["model"]
        inp = proc(images=img_bgr[..., ::-1].copy(), input_points=[[[[float(u), float(v)]]]], input_labels=[[[1]]], return_tensors="pt").to("cuda", torch.float16)
        with torch.no_grad():
            out = model(**inp)
        masks = proc.post_process_masks(out.pred_masks.float().cpu(), inp["original_sizes"])[0][0].numpy().astype(bool)
        scores = out.iou_scores.float().cpu().numpy().reshape(-1)
    except Exception as e:  # no GPU, no weights, out of memory: colour segmentation still works
        if not _state.get("warned"):
            _state["warned"] = True
            print(f"SAM3 is not available ({type(e).__name__}: {e}); using colour segmentation")
        return None
    i = int(np.argmax(scores))
    return (masks[i], float(scores[i])) if scores[i] >= min_score else None
