"""Shape-preserving camera-prefix lowering for frozen VLA inference.

The deployed SmolVLM embeddings uses masked index assignment, which creates
a data-dependent number of elements and blocks CUDA graph capture. Replace
it with a fixed-shape select, keeping the exact original patch/position math.
For fixed camera geometry the same vision kernels can then be replayed with
fresh images. No images or tokens are removed, and no cross-request visual
features are cached.
"""
import torch
from .exact_prefix_graph import EagerGraph

def install_static_camera_graph(model, scope):
    assert scope in ("image","body","batch")
    ve=model.vlm_with_expert
    root=ve.get_vlm_model()
    emb=root.vision_model.embeddings
    original=emb.forward
    original_image=ve.embed_image
    original_prefix=model.embed_prefix
    vt=root.vision_model
    original_vt=vt.forward
    original_connector=root.connector
    assert not model.training
    stats={}
    def fixed_position(pixel_values,patch_attention_mask):
        B,_,H,W=pixel_values.shape
        patches=emb.patch_embedding(pixel_values).flatten(2).transpose(1,2)
        nh,nw=H//emb.patch_size,W//emb.patch_size
        boundaries=torch.arange(1/emb.num_patches_per_side,1.,
                               1/emb.num_patches_per_side,device=pixel_values.device)
        mask=patch_attention_mask
        assert mask.shape==(B,nh,nw)
        step_h=1.0/mask[:,:,0].sum(dim=1)
        step_w=1.0/mask[:,0,:].sum(dim=1)
        hi=torch.arange(nh,device=pixel_values.device,dtype=torch.float32)
        wi=torch.arange(nw,device=pixel_values.device,dtype=torch.float32)
        hc=torch.bucketize(torch.clamp(hi[None,:]*step_h[:,None],max=1.-1e-6),
                            boundaries,right=True)
        wc=torch.bucketize(torch.clamp(wi[None,:]*step_w[:,None],max=1.-1e-6),
                            boundaries,right=True)
        ids=(hc[:,:,None]*emb.num_patches_per_side+wc[:,None,:]).reshape(B,-1)
        ids=torch.where(mask.reshape(B,-1),ids,torch.zeros_like(ids))
        return patches+emb.position_embedding(ids)
    # Validate the exact deployed implementation with an irregular mask and
    # the full camera mask before using it on actual observations.
    checked=set()
    def check(pixel_values,mask):
        key=(tuple(pixel_values.shape),pixel_values.dtype,pixel_values.device)
        if key not in checked:
            full=torch.ones_like(mask)
            partial=full.clone()
            if partial.shape[-1]>1:
                partial[:,:,-1]=False
            for test_mask in (mask,full,partial):
                torch.testing.assert_close(fixed_position(pixel_values,test_mask),
                    original(pixel_values,test_mask),atol=0,rtol=0)
            checked.add(key)
            stats["embedding_shapes_verified"]=len(checked)
    def mask_for(img):
        B,_,H,W=img.shape
        return torch.ones((B,H//emb.patch_size,W//emb.patch_size),
                          dtype=torch.bool,device=img.device)
    if scope=="body":
        from transformers.models.smolvlm.modeling_smolvlm import (
            create_bidirectional_mask, BaseModelOutputWithPooling)
        # Preserve original vision forward's mask construction outside the
        # graph. Capture patch embedding, encoder and modality projection
        # together, using the actual mask as an explicit input.
        def body(pixel_values,patch_attention_mask,attention_mask):
            x=fixed_position(pixel_values,patch_attention_mask)
            x=vt.encoder(inputs_embeds=x,attention_mask=attention_mask).last_hidden_state
            return original_connector(vt.post_layernorm(x))
        graph=EagerGraph(body)
        def image(img):
            pixels=img.to(dtype=vt.dtype)
            mask=mask_for(pixels)
            check(pixels,mask)
            # Only shape and dtype are used to construct the attention mask.
            # Use the real embedding on the first call to validate that the
            # resulting mask equals the shape-only construction.
            dummy=pixels.new_empty((pixels.shape[0],mask.shape[1]*mask.shape[2],emb.embed_dim))
            am=create_bidirectional_mask(config=vt.config,inputs_embeds=dummy,
                                        attention_mask=mask.view(pixels.shape[0],-1))
            return graph(pixels,mask,am)
        ve.embed_image=image
        stats["vision"]=graph.stats
    else:
        emb.forward=fixed_position
        graph=EagerGraph(original_image)
        def image(img):
            pixels=img.to(dtype=vt.dtype)
            check(pixels,mask_for(pixels))
            return graph(img)
        ve.embed_image=image
        stats["vision"]=graph.stats
        if scope=="batch":
            # One graph over sequential camera encoders. No change to GEMM
            # batch shape (unlike cross-camera tensor batching).
            def all_images(*images):
                return tuple(original_image(x) for x in images)
            cameras=EagerGraph(all_images)
            def prefix(images,img_masks,lang_tokens,lang_masks,state=None,**kw):
                for img in images:
                    pixels=img.to(dtype=vt.dtype)
                    check(pixels,mask_for(pixels))
                outputs=iter(cameras(*images))
                save=ve.embed_image
                ve.embed_image=lambda x:next(outputs)
                try:
                    out=original_prefix(images,img_masks,lang_tokens,lang_masks,state=state,**kw)
                    assert next(outputs,None) is None
                    return out
                finally:
                    ve.embed_image=save
            model.embed_prefix=prefix
            stats["cameras"]=cameras.stats
    def cleanup():
        emb.forward=original
        ve.embed_image=original_image
        model.embed_prefix=original_prefix
    return stats,cleanup
