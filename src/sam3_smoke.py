"""Local SAM 3 interface test with fabricated logits. No model predictions."""
from types import SimpleNamespace
import torch
from PIL import Image
from transformers import Sam3ImageProcessor, Sam3Model, Sam3Processor
from src.pcb_localize import SIZE, segments


def main():
    proc = Sam3ImageProcessor()
    rgb = Image.new("RGB",(SIZE,SIZE),color=(50,50,50))
    data = proc(images=rgb,return_tensors="pt")
    sizes = data["original_sizes"].tolist()
    assert sizes==[[SIZE,SIZE]]
    output = SimpleNamespace(pred_logits=torch.tensor([[10.,-10.]]),
                             pred_boxes=torch.tensor([[[.4,.4,.6,.6],[0.,0.,1.,1.]]]),
                             presence_logits=None,pred_masks=torch.full((1,2,32,32),-10.))
    output.pred_masks[0,0,14:18,14:18] = 10
    masks = proc.post_process_instance_segmentation(output,threshold=.5,mask_threshold=.5,
                                                   target_sizes=sizes)[0]["masks"].numpy()
    assert masks.shape==(1,SIZE,SIZE)
    assert segments(masks[0],0,0) is not None
    print("Synthetic interface only",Sam3Model.__name__,Sam3Processor.__name__,
          data["pixel_values"].shape,masks.shape)


if __name__=="__main__":
    main()
