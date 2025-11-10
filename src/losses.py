import torch.nn.functional as F

def cosine_loss(emb1, emb2):
    sim = F.cosine_similarity(emb1, emb2)
    loss = 1 - sim.mean()
    return loss