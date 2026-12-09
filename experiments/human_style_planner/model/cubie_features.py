"""Classical features expressed in the same oriented piece coordinates as CubiePolicy."""
import numpy as np
from boosted_features import features as sticker_features, PIECES, CORNER, PAIR_EDGE, sticker_ids


def features(states, history):
    loc = [i for i in range(len(PIECES)) if len(sticker_ids[i]) > 1]
    loc.sort(key=lambda i: len(sticker_ids[i]))
    groups = np.array([sticker_ids[i]+[sticker_ids[i][-1]]*(3-len(sticker_ids[i])) for i in loc])
    pairs = [(loc.index(c),loc.index(e)) for cf,ef in zip(CORNER,PAIR_EDGE) for c,e in zip(cf,ef)]
    corner,edge = np.array(pairs).T
    axes = np.array([[np.flatnonzero(groups[c]//9 == side)[0] for side in groups[e,:2]//9] for c,e in pairs])
    blocks = []
    for lo in range(0,len(states),2048):
        s=states[lo:lo+2048];h=history[lo:lo+2048]
        relative = np.take_along_axis(s[:,4::9].argsort(1),s,1)
        colors = relative[:,groups]
        code = (colors[:,:,0]*6 + colors[:,:,1])*6 + colors[:,:,2]
        match = colors == groups//9
        okay = match.all(2)
        same = np.take_along_axis(colors[:,corner], axes[None,:,:], 2) == colors[:,edge,:2]
        blocks.append(np.concatenate((sticker_features(s,h),colors.reshape(len(s),-1),code,
                match.reshape(len(s),-1),same.reshape(len(s),-1),okay[:,corner],okay[:,edge]),1).astype('uint8'))
    return np.vstack(blocks)
