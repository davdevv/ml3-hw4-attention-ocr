import torch


@torch.inference_mode()
def encode_with_reuse(models, images, device):
    assert len(models) == len(images)
    cached, memories, reused = {}, [], 0
    for model, batch in zip(models, images):
        assert not getattr(model, 'training', False)
        key = id(model)
        if key not in cached:
            memory = model.encode_images(batch.to(device))
            cached[key] = (batch, memory)
        else:
            previous, previous_memory = cached[key]
            assert batch.shape == previous.shape
            unchanged = batch.eq(previous).flatten(1).all(1)
            count = int(unchanged.sum())
            reused += count
            if count == len(batch):
                memory = previous_memory
            elif count == 0:
                memory = model.encode_images(batch.to(device))
            else:
                changed = (~unchanged).nonzero(as_tuple=False).flatten()
                new_memory = model.encode_images(batch[changed].to(device))
                memory = previous_memory.clone()
                memory.index_copy_(0, changed.to(device), new_memory)
        memories.append(memory)
    return memories, reused
